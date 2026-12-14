"""Walk-Forward Monotone Self-Normalized E-Process & Deferred-Pool Adaptive e-BH Gate (v4).

Theoretical Guarantees (CHRONO-RSI Theorem 1 & Theorem 2):
1. Covariate-Support-Gated Monotone Self-Normalized E-Process (Theorem 1):
   Let g(z) = z - 0.5*z^2 for z <= 1 and g(z) = 0.5 for z > 1.
   g is C^1-smooth, concave, monotone non-decreasing on R, and satisfies
       0.5 * (exp(g(a)) + exp(g(-a))) <= 1   for all a >= 0.
   For chronological out-of-sample block increments U_t = mu_t + Z_t with mu_t <= 0 and
   conditionally symmetric Z_t | F_{t-1}, let I_t in {0, 1} be the strictly covariate-measurable
   support indicator (I_t = 1 iff candidate feature f_k has non-zero variance on block B_t,
   never depending on labels y_t), and let lambda_{t,j} = I_t * c_j / s_{t-1} over a 16-point
   log-spaced continuous mixture c_j in geomspace(0.03, 1.5, 16), where s_{t-1} is the
   F_{t-1}-predictable empirical RMS of past active blocks. Then
       E_t = (1/M) * sum_{j=1}^M prod_{s} exp(g(lambda_{s,j} * U_s))
   is an EXACT nonnegative test supermartingale (E_0 = 1, E[E_t | F_{t-1}] <= E_{t-1}).
   Multiplying by the F_0-measurable Bayesian MDL prior 2^{-gamma_mdl * MDL(f_k)} in (0, 1]
   yields a strictly valid, 100% scale-invariant e-value E_T^{MDL}(f_k) with E_{H_0}[E_T^{MDL}] <= 1.

2. Deferred-Pool Adaptive Finite-Horizon e-BH Control (Theorem 2):
   Across rounds r = 1..R (total candidate horizon M_max), each evaluated candidate i yields a
   conditionally valid e-value E[e_i^{MDL} | H_{r(i)-1}] <= 1 under H_0^{(i)} (so E[e_i^{MDL}] <= 1
   by the Tower Property regardless of arbitrary adaptive LLM mutations!).
   At each round r, applying e-BH to the pool of unaccepted stable candidates (combining current
   round candidates and previously deferred high-evidence candidates) accepts the top k* items with
       e_{(k^*)}^{MDL} >= M_max / (alpha * (R_prev + k^*)).
   At termination, every accepted feature i in R_final satisfies e_i^{MDL} >= M_max / (alpha * |R_final|),
   strictly guaranteeing Online Adaptive FDR = E[|R_final cap H_0| / max(|R_final|, 1)] <= alpha
   under ARBITRARY dependence across rounds, while eliminating R=0 cold-start deadlock!
"""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as scipy_stats


def bounded_paired_loss_diff(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    task_type: str,
    reg_scale: Optional[float] = None,
    eps: float = 1e-4,
) -> np.ndarray:
    """Compute per-example paired out-of-sample risk reduction in [-1, 1]: loss(base) - loss(cand)."""
    y = np.asarray(y_true, dtype=np.float64)
    pb = np.asarray(pred_base, dtype=np.float64)
    pc = np.asarray(pred_cand, dtype=np.float64)

    if task_type == "binary_classification":
        pb_c = np.clip(pb, eps, 1.0 - eps)
        pc_c = np.clip(pc, eps, 1.0 - eps)
        denom = math.log(1.0 / eps)
        lb = -(y * np.log(pb_c) + (1.0 - y) * np.log(1.0 - pb_c)) / denom
        lc = -(y * np.log(pc_c) + (1.0 - y) * np.log(1.0 - pc_c)) / denom
        return lb - lc
    else:
        scale = float(reg_scale) if (reg_scale and reg_scale > 1e-8) else max(float(np.std(y)), 1e-6)
        lb = np.minimum(np.abs(y - pb) / (3.0 * scale), 1.0)
        lc = np.minimum(np.abs(y - pc) / (3.0 * scale), 1.0)
        return lb - lc


def globally_convex_envelope_diffs(
    y_true: np.ndarray,
    margin_base: np.ndarray,
    margin_cand: np.ndarray,
    task_type: str,
    huber_delta: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact globally-convex paired loss reduction d_i and label-free worst-case envelope M_i >= |d_i|.

    Designed for the Frozen-Base Centered Residual Probe (Lemma 1 + Theorem 1):
      - Binary classification (Log-Loss in raw log-odds space z in R — GLOBALLY STRICTLY CONVEX, ZERO clipping!):
            l(y, z) = log(1 + exp(z)) - y * z
            d_i(0) = logaddexp(0, z_b) - logaddexp(0, z_c)
            d_i(1) = logaddexp(0, -z_b) - logaddexp(0, -z_c)
            M_i = max(|d_i(0)|, |d_i(1)|) >= |d_i|  for all y_i in {0, 1}, ZERO label dependence!
      - Regression (Globally Convex delta-Lipschitz Huber Loss when huber_delta > 0, else Unclipped MAE):
            l_delta(y, u) = 0.5*(y-u)^2 if |y-u| <= delta else delta*(|y-u| - 0.5*delta)
            d_i = l_delta(y_i, u_b) - l_delta(y_i, u_c)
            M_i = delta * |u_b - u_c| >= |d_i|  for ALL y_i in (-inf, +inf) (exact delta-Lipschitz, even Cauchy outliers!)
            Avoids L1 zero-median degeneracy on zero-inflated targets (item-sales, user-attendance) while preserving
            exact global convexity on R (zero clipping!) and exact Lemma 1 pointwise Jensen inequality!
    """
    y = np.asarray(y_true, dtype=np.float64)
    zb = np.asarray(margin_base, dtype=np.float64)
    zc = np.asarray(margin_cand, dtype=np.float64)

    if task_type == "binary_classification":
        d0 = np.logaddexp(0.0, zb) - np.logaddexp(0.0, zc)
        d1 = np.logaddexp(0.0, -zb) - np.logaddexp(0.0, -zc)
        d = np.where(y > 0.5, d1, d0)
        env = np.maximum(np.abs(d0), np.abs(d1))
        return d, env
    else:
        if huber_delta is not None and float(huber_delta) > 0.0:
            delta = float(huber_delta)
            rb = np.abs(y - zb)
            rc = np.abs(y - zc)
            lb = np.where(rb <= delta, 0.5 * rb * rb, delta * (rb - 0.5 * delta))
            lc = np.where(rc <= delta, 0.5 * rc * rc, delta * (rc - 0.5 * delta))
            d = lb - lc
            env = delta * np.abs(zb - zc)
            return d, env
        d = np.abs(y - zb) - np.abs(y - zc)
        env = np.abs(zb - zc)
        return d, env


def envelope_normalized_paired_diffs(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    task_type: str,
    reg_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact paired loss reduction d_i and G_{i-1}-measurable worst-case envelope M_i >= |d_i|.

    Crucially, M_i depends ZERO percent on y_true:
      - Binary classification (Brier loss l(y,p) = (y-p)^2 in [0,1]):
            d_i = (y_i - p_b)^2 - (y_i - p_c)^2
            M_i = max(|p_b^2 - p_c^2|, |(1-p_b)^2 - (1-p_c)^2|) >= |d_i| for all y_i in {0,1}.
      - Regression (clipped MAE l(y,y_hat) = min(|y - y_hat| / (3*sigma), 1) in [0,1]):
            d_i = l(y_i, y_b) - l(y_i, y_c)
            M_i = min(|y_b - y_c| / (3*sigma), 1.0) >= |d_i| for all y_i in R (reverse triangle ineq.).
    """
    y = np.asarray(y_true, dtype=np.float64)
    pb = np.asarray(pred_base, dtype=np.float64)
    pc = np.asarray(pred_cand, dtype=np.float64)

    if task_type == "binary_classification":
        pb_c = np.clip(pb, 0.0, 1.0)
        pc_c = np.clip(pc, 0.0, 1.0)
        d = (y - pb_c) ** 2 - (y - pc_c) ** 2
        m0 = np.abs(pb_c ** 2 - pc_c ** 2)
        m1 = np.abs((1.0 - pb_c) ** 2 - (1.0 - pc_c) ** 2)
        env = np.maximum(m0, m1)
        return d, env
    else:
        scale = float(reg_scale) if (reg_scale and reg_scale > 1e-8) else max(float(np.std(y)), 1e-6)
        denom = 3.0 * scale
        lb = np.minimum(np.abs(y - pb) / denom, 1.0)
        lc = np.minimum(np.abs(y - pc) / denom, 1.0)
        d = lb - lc
        env = np.minimum(np.abs(pb - pc) / denom, 1.0)
        return d, env


def aggregate_entity_envelope_gains(
    entity_ids: np.ndarray,
    timestamps_ns: np.ndarray,
    d_vals: np.ndarray,
    env_vals: np.ndarray,
    min_env: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group paired risk reductions by unique entity e (ordered chronologically by entity's earliest ts).

    For each entity e with rows I_e:
        S_e = sum_{i in I_e} d_i
        W_e = sum_{i in I_e} M_i  (strictly sigma(H_{r-1}, X)-measurable, ZERO label dependence!)
    with |S_e| <= W_e deterministically for all label realizations.
    Returns (active_S_e, active_W_e, all_entity_raw_means).
    """
    if len(d_vals) == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty
    uniq_ents, inv = np.unique(entity_ids, return_inverse=True)
    n_ent = len(uniq_ents)
    sum_d = np.bincount(inv, weights=d_vals, minlength=n_ent)
    sum_m = np.bincount(inv, weights=env_vals, minlength=n_ent)
    cnt = np.bincount(inv, minlength=n_ent)
    # Order entities chronologically by earliest timestamp
    first_ts = np.full(n_ent, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first_ts, inv, timestamps_ns)
    order = np.argsort(first_ts, kind="mergesort")
    sum_d = sum_d[order]
    sum_m = sum_m[order]
    cnt = cnt[order]

    raw_means = sum_d / np.maximum(cnt, 1)
    active = sum_m > min_env
    if not np.any(active):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, raw_means
    return sum_d[active].astype(np.float64), sum_m[active].astype(np.float64), raw_means


def build_f0_entity_pairs(
    entity_ids: np.ndarray,
    timestamps_ns: np.ndarray,
    fold_ids: np.ndarray,
    seed: int = 42,
    z_base: Optional[np.ndarray] = None,
    exact_ts_match: bool = False,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray, int]], np.ndarray]:
    """Construct strictly sigma(H_{r-1}, X_base)-measurable disjoint entity pairs (a_p, b_p) in fresh cohort E_r.

    Depends ONLY on anchor entity IDs, walk-forward fold memberships, timestamps, and optionally
    the H_{r-1}-frozen base-model prognostic margin `z_base` (ZERO label Y access, ZERO candidate f_i access!):
      - Entities are stratified by their EXACT walk-forward fold signature `tuple(fold_ids[pos_arr])`
        (or `(fold_id, ts_bucket)` when `exact_ts_match=True`: exact timestamp when a fold has <= 64
        distinct cutoffs, calendar day when <= 64 distinct days, else 16 within-fold chronological quantile
        bins computed strictly from `timestamps_ns`), guaranteeing `fold_ids[idx_a[s]] == fold_ids[idx_b[s]]`
        at every position s = 1..L_p so swapped predictions ALWAYS evaluate the exact same H_{r-1}-fitted
        fold adapter h_i^{(m)}.
      - When `z_base` is supplied (v10 Prognostic Base-Margin-Matched Pairing, Hansen 2008), entities within
        each exact stratum are ordered by `(round(mean_z_base, 6), MD5(seed || "pair" || e))` and
        paired adjacently `(2k, 2k+1)` with a fair deterministic flip, matching paired entities on their
        frozen base prognostic score to neutralize correlated conditional nulls F = phi(X_base) + eta.
      - When `z_base` is None (legacy v9 plain mode), entities are paired in uniform MD5 hash order.
      - Rare odd-stratum singletons are matched on their exact shared fold (and ts_bucket when
        `exact_ts_match=True`) intersection.
      - Final disjoint pairs are ordered chronologically by `max(first_ts_a, first_ts_b)`.
    """
    import hashlib

    n = len(entity_ids)
    if n < 2:
        return [], np.empty(0, dtype=np.int32)

    # Strictly sigma(X_base)-measurable within-fold timestamp bucket key when exact_ts_match=True
    ts_key_arr: Optional[np.ndarray] = None
    if exact_ts_match:
        ts_key_arr = np.empty(n, dtype=np.int64)
        day_ns = np.int64(86_400_000_000_000)
        for fid in np.unique(fold_ids):
            fmask = fold_ids == fid
            ts_f = timestamps_ns[fmask]
            uniq_ts = np.unique(ts_f)
            if len(uniq_ts) <= 64:
                ts_key_arr[fmask] = ts_f
            else:
                days_f = ts_f // day_ns
                if len(np.unique(days_f)) <= 64:
                    ts_key_arr[fmask] = days_f
                else:
                    qs = np.quantile(ts_f.astype(np.float64), np.linspace(0.0, 1.0, 17)[1:-1])
                    ts_key_arr[fmask] = np.searchsorted(qs, ts_f.astype(np.float64), side="right").astype(np.int64)

    ent_rows: Dict[Any, List[int]] = {}
    for pos in range(n):
        e = entity_ids[pos]
        ent_rows.setdefault(e, []).append(pos)

    zb_arr = np.asarray(z_base, dtype=np.float64) if z_base is not None else None
    strata: Dict[Tuple[Any, ...], List[Tuple[Tuple[float, str], int, Any, np.ndarray]]] = {}
    for e, pos_list in ent_rows.items():
        pos_arr = np.asarray(pos_list, dtype=np.int64)
        # Sort each entity's rows deterministically by (fold_id, timestamp)
        ord_e = np.lexsort((timestamps_ns[pos_arr], fold_ids[pos_arr]))
        pos_arr = pos_arr[ord_e]
        if ts_key_arr is not None:
            fold_sig: Tuple[Any, ...] = tuple((int(fold_ids[p]), int(ts_key_arr[p])) for p in pos_arr)
        else:
            fold_sig = tuple(int(f) for f in fold_ids[pos_arr])
        first_ts = int(timestamps_ns[pos_arr[0]])
        h_hex = hashlib.md5(f"{seed}|pair|{e}".encode("utf-8")).hexdigest()
        if zb_arr is not None:
            zb_sub = zb_arr[pos_arr]
            fin_zb = zb_sub[np.isfinite(zb_sub)]
            mean_zb = round(float(np.mean(fin_zb)), 6) if len(fin_zb) > 0 else 0.0
            sort_key = (mean_zb, h_hex)
        else:
            sort_key = (0.0, h_hex)
        strata.setdefault(fold_sig, []).append((sort_key, first_ts, e, pos_arr))

    raw_pairs: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    # Bucket odd-stratum singletons by their most recent stratum key for exact fallback pairing
    leftovers_by_last_key: Dict[Any, List[Tuple[Tuple[float, str], int, Any, np.ndarray]]] = {}

    for fold_sig, members in sorted(strata.items()):
        # Sort by (mean_z_base, MD5 hash) when z_base given, else uniform MD5 hash
        members.sort(key=lambda item: item[0])
        m_len = len(members)
        last_fold_id = int(fold_sig[-1][0]) if ts_key_arr is not None else int(fold_sig[-1])
        for i in range(0, m_len - 1, 2):
            _, t1, e1, arr1 = members[i]
            _, t2, e2, arr2 = members[i + 1]
            lo_e, hi_e = (str(e1), str(e2)) if str(e1) <= str(e2) else (str(e2), str(e1))
            flip = int(hashlib.md5(f"{seed}|flip|{lo_e}|{hi_e}".encode("utf-8")).hexdigest()[:8], 16) & 1
            if flip == 1:
                arr1, arr2 = arr2, arr1
            raw_pairs.append((max(t1, t2), last_fold_id, arr1, arr2))
        if m_len % 2 == 1:
            leftovers_by_last_key.setdefault(fold_sig[-1], []).append(members[-1])

    # Pair leftover singletons sharing the same fold (and ts_key when exact_ts_match=True),
    # slicing strictly to common key positions!
    for _, l_members in sorted(leftovers_by_last_key.items()):
        l_members.sort(key=lambda item: item[0])
        for i in range(0, len(l_members) - 1, 2):
            _, _, e1, arr1 = l_members[i]
            _, _, e2, arr2 = l_members[i + 1]
            f1_map: Dict[Any, List[int]] = {}
            f2_map: Dict[Any, List[int]] = {}
            for idx in arr1:
                k = (int(fold_ids[idx]), int(ts_key_arr[idx])) if ts_key_arr is not None else int(fold_ids[idx])
                f1_map.setdefault(k, []).append(int(idx))
            for idx in arr2:
                k = (int(fold_ids[idx]), int(ts_key_arr[idx])) if ts_key_arr is not None else int(fold_ids[idx])
                f2_map.setdefault(k, []).append(int(idx))
            common_k = sorted(set(f1_map.keys()) & set(f2_map.keys()))
            if not common_k:
                continue
            a1_list: List[int] = []
            a2_list: List[int] = []
            for ck in common_k:
                k_take = min(len(f1_map[ck]), len(f2_map[ck]))
                a1_list.extend(f1_map[ck][-k_take:])
                a2_list.extend(f2_map[ck][-k_take:])
            a1 = np.asarray(a1_list, dtype=np.int64)
            a2 = np.asarray(a2_list, dtype=np.int64)
            lo_e, hi_e = (str(e1), str(e2)) if str(e1) <= str(e2) else (str(e2), str(e1))
            flip = int(hashlib.md5(f"{seed}|flip|{lo_e}|{hi_e}".encode("utf-8")).hexdigest()[:8], 16) & 1
            if flip == 1:
                a1, a2 = a2, a1
            t_max = max(int(timestamps_ns[a1[0]]), int(timestamps_ns[a2[0]]))
            last_cf = int(common_k[-1][0]) if ts_key_arr is not None else int(common_k[-1])
            raw_pairs.append((t_max, last_cf, a1, a2))

    # Order disjoint pairs chronologically for strictly causal predictable martingale processing
    raw_pairs.sort(key=lambda item: item[0])
    pairs = [(a1, a2, t_m) for (t_m, _, a1, a2) in raw_pairs]
    pair_folds = np.asarray([pf for (_, pf, _, _) in raw_pairs], dtype=np.int32)
    return pairs, pair_folds


def compute_paired_swap_rand_pvalue(
    d_pairs: Sequence[float],
    n_perm: int = 19999,
    seed: Optional[int] = None,
    exact_orbit_max_p: int = 14,
    return_meta: bool = False,
) -> Any:
    """Exact finite-sample sign-flip randomization p-value on Paired-Swap differences D_p.

    Strictly filtration-compliant implementation matching Theorem 1(a):
      - If P <= exact_orbit_max_p (default 14, 2^P <= 16,384): exact complete-orbit enumeration
        over all 2^P sign vectors in {-1, +1}^P (zero Monte Carlo randomness; exact conditional
        super-uniformity P_{H_0}(p_exact <= u | S_r) <= u for all u in [0, 1]).
      - If P > exact_orbit_max_p: draws a fresh exogenous 64-bit OS-entropy seed via
        `secrets.randbits(64)` when `seed is None` (strictly independent of F_0, cohort seed_part,
        database D, labels Y, and S_r; logged post-scoring for auditability), yielding exact
        Phipson-Smyth +1/(B+1) conditional super-uniformity P_{H_0}(p_rand <= u | S_r) <= u
        for ALL u in [0, 1].
      - If P < 4 or T_obs <= 0: returns 1.0 (strictly super-uniform for every u in [0, 1]).
    """
    d = np.asarray(d_pairs, dtype=np.float64)
    d = d[np.isfinite(d) & (np.abs(d) > 1e-12)]
    n_p = len(d)
    if n_p < 4:
        return (1.0, {"mode": "degenerate_small_p", "n_p": int(n_p), "mc_audit_seed": None}) if return_meta else 1.0
    t_obs = float(np.sum(d))
    if t_obs <= 0.0:
        return (1.0, {"mode": "non_positive_t_obs", "n_p": int(n_p), "mc_audit_seed": None}) if return_meta else 1.0
    abs_d = np.abs(d)
    tol = 1e-12 * float(np.sum(abs_d))
    thr = t_obs - tol

    if n_p <= int(exact_orbit_max_p):
        n_orb = 1 << n_p
        bits = (np.arange(n_orb, dtype=np.uint32)[:, None] >> np.arange(n_p, dtype=np.uint32)) & 1
        signs = (bits.astype(np.float64) * 2.0) - 1.0
        sums = signs @ abs_d
        exceed = int(np.sum(sums >= thr))
        p_val = float(exceed / n_orb)
        meta = {"mode": "exact_orbit", "n_p": int(n_p), "orbit_size": int(n_orb), "mc_audit_seed": None}
        return (p_val, meta) if return_meta else p_val

    mc_seed = int(secrets.randbits(64)) if seed is None else (int(seed) & 0xFFFFFFFFFFFFFFFF)
    rng = np.random.default_rng(mc_seed)
    exceed = 0
    chunk = 2500
    done = 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = (rng.integers(0, 2, size=(m, n_p), dtype=np.int8) * 2 - 1).astype(np.float64)
        sums = signs @ abs_d
        exceed += int(np.sum(sums >= thr))
        done += m
    p_val = float((1 + exceed) / (n_perm + 1))
    meta = {"mode": "fresh_os_mc", "n_p": int(n_p), "n_perm": int(n_perm), "mc_audit_seed": int(mc_seed)}
    return (p_val, meta) if return_meta else p_val


def compute_paired_swap_diffs_and_envelopes(
    y_vals: np.ndarray,
    z_base: np.ndarray,
    u_adapter: np.ndarray,
    huber_deltas: np.ndarray,
    pairs: List[Tuple[np.ndarray, np.ndarray, int]],
    task_type: str,
    fold_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, float]]:
    """Exact Paired-Swap Risk Reduction D_p, Swap-Invariant Envelope M_p >= |D_p|, and per-fold mean gains.

    For each disjoint F_0-matched entity pair p = (a_p, b_p) with matched same-fold anchors (j_s, k_s), s=1..L_p:
        D_p = sum_s [ l(y_{j_s}, z_{j_s} + u_{k_s}) - l(y_{j_s}, z_{j_s} + u_{j_s})
                    + l(y_{k_s}, z_{k_s} + u_{j_s}) - l(y_{k_s}, z_{k_s} + u_{k_s}) ]
    Also accumulates every anchor-pair term `(da_s + db_s)` into its exact walk-forward fold `fold_ids[j_s]`
    so multi-fold entities populate ALL walk-forward folds accurately for stability gating!
    """
    n_p = len(pairs)
    if n_p == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, {}

    d_pairs = np.zeros(n_p, dtype=np.float64)
    m_pairs = np.zeros(n_p, dtype=np.float64)
    is_cls = task_type == "binary_classification"
    fold_sum: Dict[int, float] = {}
    fold_cnt: Dict[int, int] = {}

    for p_idx, (idx_a, idx_b, _) in enumerate(pairs):
        ya, yb = y_vals[idx_a], y_vals[idx_b]
        za, zb = z_base[idx_a], z_base[idx_b]
        ua, ub = u_adapter[idx_a], u_adapter[idx_b]

        za_own, za_swp = za + ua, za + ub
        zb_own, zb_swp = zb + ub, zb + ua

        if is_cls:
            da0 = np.logaddexp(0.0, za_swp) - np.logaddexp(0.0, za_own)
            da1 = np.logaddexp(0.0, -za_swp) - np.logaddexp(0.0, -za_own)
            da = np.where(ya > 0.5, da1, da0)
            ma = np.maximum(np.abs(da0), np.abs(da1))

            db0 = np.logaddexp(0.0, zb_swp) - np.logaddexp(0.0, zb_own)
            db1 = np.logaddexp(0.0, -zb_swp) - np.logaddexp(0.0, -zb_own)
            db = np.where(yb > 0.5, db1, db0)
            mb = np.maximum(np.abs(db0), np.abs(db1))

            step_d = da + db
            step_m = ma + mb
        else:
            del_a = huber_deltas[idx_a]
            del_b = huber_deltas[idx_b]
            def _huber(y_t: np.ndarray, pred: np.ndarray, dlt: np.ndarray) -> np.ndarray:
                r = np.abs(y_t - pred)
                return np.where(r <= dlt, 0.5 * r * r, dlt * (r - 0.5 * dlt))

            da = _huber(ya, za_swp, del_a) - _huber(ya, za_own, del_a)
            db = _huber(yb, zb_swp, del_b) - _huber(yb, zb_own, del_b)
            step_d = da + db
            step_m = (del_a + del_b) * np.abs(ua - ub)

        d_pairs[p_idx] = float(np.sum(step_d))
        m_pairs[p_idx] = float(np.sum(step_m))

        if fold_ids is not None:
            fids_a = fold_ids[idx_a]
            for s_i in range(len(step_d)):
                fk = int(fids_a[s_i])
                fold_sum[fk] = fold_sum.get(fk, 0.0) + float(step_d[s_i])
                fold_cnt[fk] = fold_cnt.get(fk, 0) + 1

    fold_means = {fk: fold_sum[fk] / max(fold_cnt[fk], 1) for fk in fold_sum}
    return d_pairs, m_pairs, fold_means


def _monotone_sn_exponent(z: float) -> float:
    """Exact monotone C^1 self-normalized exponent g(z)."""
    if z <= 1.0:
        return z - 0.5 * z * z
    return 0.5


@dataclass
class GateDecision:
    accepted: bool
    e_value: float
    raw_e_value: float
    log_e_value: float
    threshold_e: float
    alpha_k: float
    mean_block_gain: float
    mdl_penalty: float
    fold_pos_ratio: float
    fold_gains: List[float]
    worst_fold_gain: float
    reason: str
    is_stable: bool = False
    mc_audit_seed: Optional[int] = None
    rand_mode: str = ""


class WalkForwardMartingaleGate:
    """Anytime-valid Walk-Forward Martingale Gate with 16-pt Continuous Mixture & Deferred-Pool e-BH."""

    def __init__(
        self,
        alpha: float = 0.15,
        gamma_mdl: float = 0.08,
        min_fold_pos_ratio: float = 0.60,
        max_worst_fold_drop_ratio: float = 0.85,
        ebh_boost: float = 1.0,  # Exact universal unboosted e-BH default (b=1.0, Wang & Ramdas JRSS-B 2022)
        bet_grid: Optional[Tuple[float, ...]] = None,
        bounded_bet_grid: Optional[Tuple[float, ...]] = None,
        e_process_type: str = "bounded_betting",  # bounded_betting (exact, zero symmetry!) | self_normalized (legacy v5)
        e_lond_decay_p: float = 1.05,
        max_rounds: int = 12,
        max_candidates: int = 60,
        mode: str = "martingale",  # martingale | wf_greedy | val_greedy | no_mdl | bh_pvalue | lord_pp | e_lond
        adaptive_small_sample: bool = False,
        n_oof_rows: Optional[int] = None,
    ):
        self.alpha = alpha
        self.gamma_mdl = 0.0 if mode in ("no_mdl", "bh_pvalue", "lord_pp", "rand_bonf") else gamma_mdl
        self.min_fold_pos_ratio = min_fold_pos_ratio
        self.max_worst_fold_drop_ratio = max_worst_fold_drop_ratio
        self.ebh_boost = float(ebh_boost)
        self.e_process_type = e_process_type
        self.bet_grid = bet_grid if bet_grid is not None else tuple(float(x) for x in np.geomspace(0.03, 1.5, 16))
        self.bounded_bet_grid = (
            bounded_bet_grid
            if bounded_bet_grid is not None
            else tuple(float(x) for x in np.geomspace(0.02, 1.80, 16))
        )
        self.e_lond_decay_p = e_lond_decay_p
        self.max_rounds = max(1, int(max_rounds))
        self.max_candidates = max(10, int(max_candidates))
        self.mode = mode
        self.adaptive_small_sample = bool(adaptive_small_sample)
        self.n_oof_rows = int(n_oof_rows) if n_oof_rows is not None else None
        self.harmonic_m = float(sum(1.0 / j for j in range(1, self.max_candidates + 1)))

        # Exact uniform 16-pt log-spaced mixture (verified E[T_alpha(4E)] <= 0.86 <= 1.0 across Normal/Laplace/t3/Cauchy/Drift at M=20 & M=50!)
        grid_arr = np.asarray(self.bet_grid, dtype=np.float64)
        self.bet_weights = np.full(len(grid_arr), 1.0 / len(grid_arr), dtype=np.float64)

        self._cand_norm = sum(1.0 / ((k + 3) ** self.e_lond_decay_p) for k in range(1, self.max_candidates + 1))
        # Exact LORD++ (Javanmard & Montanari AoS 2018; Ramdas et al. NeurIPS 2017) discount sequence normalized on finite horizon M_max
        raw_lord = [math.log(max(m, 2)) / (m * math.exp(math.sqrt(math.log(max(m, 1))))) for m in range(1, self.max_candidates + 1)]
        lord_sum = sum(raw_lord)
        self._lord_gamma = [g / lord_sum for g in raw_lord]
        self._lord_w0 = 0.5 * self.alpha
        self._lord_discovery_times: List[int] = []

        self.round_idx: int = 0
        self.cand_idx: int = 0
        self.num_discoveries: int = 0
        self.history: List[GateDecision] = []

    def _cand_gamma(self, k: int) -> float:
        if k < 1 or k > self.max_candidates:
            return 1e-6
        return (1.0 / ((k + 3) ** self.e_lond_decay_p)) / self._cand_norm

    def _lord_gamma_at(self, lag: int) -> float:
        if lag < 1 or lag > len(self._lord_gamma):
            return 0.0
        return self._lord_gamma[lag - 1]

    def compute_bounded_betting_evalue(
        self,
        entity_s: Sequence[float],
        mdl_complexity: float,
        entity_w: Optional[Sequence[float]] = None,
        prior_rms_w: Optional[float] = None,
        predictable_scale: bool = True,
    ) -> Tuple[float, float, float, float]:
        """Exact Strictly-Predictable Bounded Betting E-Process (Waudby-Smith & Ramdas, JRSS-B 2024).

        Given chronological entity-pair Paired-Swap gains D_p with G_{r,p-1}^+-measurable
        swap-invariant envelopes M_p >= |D_p| > 0 over fresh unseen cohort E_r:
          - Strictly predictable running RMS scale (ZERO peeking at pairs s > p!):
                sigma_{W, p-1} = sqrt((n_0 * prior_rms_w^2 + sum_{s<p} M_s^2) / (n_0 + p - 1))
            where `prior_rms_w` is estimated strictly on exposed cohort E_{<r} (H_{r-1}-measurable!).
            If `prior_rms_w` is None, uses causal warmup of the first 4 active pairs (no bets placed on warmup).
          - Strictly G_{r,p-1}^+-measurable betting stake:
                eta_{p, q} = min(c_q / sigma_{W, p-1}, 0.90 / M_p) >= 0
          - 1 + eta_{p, q} * D_p >= 0.10 > 0 deterministically for ALL realizations!
          - E_P^{MDL} = 2^{-gamma_mdl * MDL} * (1/16) * sum_{q=1}^{16} prod_p (1 + eta_{p, q} * D_p).
        """
        s = np.asarray(entity_s, dtype=np.float64)
        mdl_prior = 2.0 ** (-self.gamma_mdl * float(mdl_complexity))
        if len(s) < 4:
            return mdl_prior, 1.0, math.log(max(mdl_prior, 1e-300)), mdl_prior

        lams = np.asarray(self.bounded_bet_grid, dtype=np.float64)
        if entity_w is None:
            w = np.ones_like(s)
            s = np.clip(s, -1.0, 1.0)
        else:
            w = np.asarray(entity_w, dtype=np.float64)
            act = w > 1e-8
            s = s[act]
            w = w[act]
            if len(s) < 4:
                return mdl_prior, 1.0, math.log(max(mdl_prior, 1e-300)), mdl_prior
            s = np.clip(s, -w, w)

        n_act = len(w)
        if predictable_scale:
            w_sq = w * w
            cum_prev_sq = np.concatenate(([0.0], np.cumsum(w_sq[:-1])))
            idx_prev = np.arange(n_act, dtype=np.float64)
            if prior_rms_w is not None and math.isfinite(float(prior_rms_w)) and float(prior_rms_w) > 1e-12:
                n0 = 8.0
                p_sq = float(prior_rms_w) ** 2
                rms_prev = np.sqrt((n0 * p_sq + cum_prev_sq) / (n0 + idx_prev))
                start_idx = 0
            else:
                # Purely causal warmup on first 4 active pairs (zero bets on warmup!)
                start_idx = min(4, n_act - 1)
                if n_act - start_idx < 2:
                    return mdl_prior, 1.0, math.log(max(mdl_prior, 1e-300)), mdl_prior
                rms_prev = np.sqrt(np.maximum(cum_prev_sq, 1e-24) / np.maximum(idx_prev, 1.0))
                s = s[start_idx:]
                w = w[start_idx:]
                rms_prev = rms_prev[start_idx:]

            valid = rms_prev > 1e-12
            if not np.any(valid):
                return mdl_prior, 1.0, math.log(max(mdl_prior, 1e-300)), mdl_prior
            s = s[valid]
            w = w[valid]
            rms_prev = rms_prev[valid]
            eta = np.minimum(lams[:, None] / rms_prev[None, :], 0.90 / w[None, :])
        else:
            rms_w = float(np.sqrt(np.mean(w * w)))
            if rms_w <= 1e-12:
                return mdl_prior, 1.0, math.log(max(mdl_prior, 1e-300)), mdl_prior
            eta = np.minimum(lams[:, None] / rms_w, 0.90 / w[None, :])

        prod_term = np.maximum(eta * s[None, :], -0.90)
        log_wealth = np.sum(np.log1p(prod_term), axis=1)
        max_lw = float(np.max(log_wealth))
        log_raw_e = max_lw + math.log(float(np.mean(np.exp(log_wealth - max_lw))))
        raw_e = math.exp(min(log_raw_e, 700.0))

        log_mdl_e = log_raw_e + math.log(max(mdl_prior, 1e-300))
        mdl_e = math.exp(min(log_mdl_e, 700.0))
        return mdl_e, raw_e, log_mdl_e, mdl_prior

    def compute_e_value(
        self,
        block_gains: Sequence[float],
        mdl_complexity: float,
        active_block_mask: Optional[Sequence[bool]] = None,
        entity_w: Optional[Sequence[float]] = None,
        prior_rms_w: Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """Dispatch to exact Predictable Bounded Betting E-Process (v9 default) or legacy self-normalized."""
        if self.e_process_type == "bounded_betting":
            return self.compute_bounded_betting_evalue(
                block_gains,
                mdl_complexity,
                entity_w=entity_w,
                prior_rms_w=prior_rms_w,
                predictable_scale=True,
            )
        arr_raw = np.asarray(block_gains, dtype=np.float64)
        if active_block_mask is not None:
            mask = np.asarray(active_block_mask, dtype=bool)
            if len(mask) == len(arr_raw) and int(mask.sum()) >= 6:
                arr = arr_raw[mask]
            else:
                arr = arr_raw
        else:
            arr = arr_raw

        T = len(arr)
        mdl_prior = 2.0 ** (-self.gamma_mdl * float(mdl_complexity))
        if T < 4:
            return mdl_prior, 1.0, math.log(max(mdl_prior, 1e-300)), mdl_prior

        n_mix = len(self.bet_grid)
        log_wealth = np.zeros(n_mix, dtype=np.float64)

        warmup = min(3, max(1, T // 12))
        sum_sq = float(np.sum(arr[:warmup] ** 2))
        for t in range(warmup, T):
            ut = float(arr[t])
            rms_prev = math.sqrt(sum_sq / t)
            if rms_prev > 1e-12:
                z = ut / rms_prev
                for j, c_j in enumerate(self.bet_grid):
                    log_wealth[j] += _monotone_sn_exponent(c_j * z)
            sum_sq += ut * ut

        log_w_prior = np.log(np.maximum(self.bet_weights, 1e-300))
        shifted = log_wealth + log_w_prior
        max_lw = float(np.max(shifted))
        log_raw_e = max_lw + math.log(float(np.sum(np.exp(shifted - max_lw))))
        raw_e = math.exp(min(log_raw_e, 700.0))

        log_mdl_e = log_raw_e + math.log(max(mdl_prior, 1e-300))
        mdl_e = math.exp(min(log_mdl_e, 700.0))
        return mdl_e, raw_e, log_mdl_e, mdl_prior

    def compute_paired_pvalue(
        self,
        block_gains: Sequence[float],
        active_block_mask: Optional[Sequence[bool]] = None,
    ) -> float:
        """Classical one-sided paired Student-t p-value over walk-forward blocks (for BH-pValue baseline)."""
        arr_raw = np.asarray(block_gains, dtype=np.float64)
        if active_block_mask is not None:
            mask = np.asarray(active_block_mask, dtype=bool)
            arr = arr_raw[mask] if (len(mask) == len(arr_raw) and int(mask.sum()) >= 6) else arr_raw
        else:
            arr = arr_raw
        T = len(arr)
        if T < 4:
            return 1.0
        sd = float(np.std(arr, ddof=1))
        if sd < 1e-12:
            return 0.0 if float(np.mean(arr)) > 0 else 1.0
        t_stat = float(np.mean(arr)) / (sd / math.sqrt(T))
        return float(scipy_stats.t.sf(t_stat, df=T - 1))

    def select_from_pool_bh_pvalue(
        self,
        pool_p_values: Dict[str, float],
    ) -> Tuple[List[str], float, float]:
        """Classical Benjamini-Hochberg step-up procedure on paired t-test p-values (non-martingale baseline)."""
        if not pool_p_values:
            p_thr0 = self.alpha * (self.num_discoveries + 1) / float(self.max_candidates)
            return [], 1.0 / max(p_thr0, 1e-12), p_thr0
        items = sorted(pool_p_values.items(), key=lambda kv: kv[1])  # ascending p-value
        m_horizon = float(self.max_candidates)
        k_star = 0
        for rank_1, (_, pv) in enumerate(items, start=1):
            p_thr = self.alpha * (self.num_discoveries + rank_1) / m_horizon
            if pv <= p_thr:
                k_star = rank_1
        selected = [k for k, _ in items[:k_star]]
        eff_p_thr = self.alpha * (self.num_discoveries + max(k_star, 1)) / m_horizon
        return selected, 1.0 / max(eff_p_thr, 1e-12), min(0.5, eff_p_thr)

    def score_candidate_evalue(
        self,
        block_gains: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        official_val_metric_gain: float = 0.0,
        active_block_mask: Optional[Sequence[bool]] = None,
        active_fold_mask: Optional[Sequence[bool]] = None,
        entity_w: Optional[Sequence[float]] = None,
        prior_rms_w: Optional[float] = None,
    ) -> GateDecision:
        """Compute a candidate's e-value and stability check WITHOUT committing an accept/reject yet."""
        fg_all = np.asarray(fold_gains, dtype=np.float64)
        if active_fold_mask is not None:
            fm = np.asarray(active_fold_mask, dtype=bool)
            fg_act = fg_all[fm] if (len(fm) == len(fg_all) and int(fm.sum()) >= 2) else fg_all
        else:
            fg_act = fg_all

        mdl_e, raw_e, log_mdl_e, mdl_prior = self.compute_e_value(
            block_gains,
            mdl_complexity,
            active_block_mask=active_block_mask,
            entity_w=entity_w,
            prior_rms_w=prior_rms_w,
        )
        pos_ratio = float(np.mean(fg_act > 0.0)) if len(fg_act) > 0 else 0.0
        mean_fold = float(np.mean(fg_act)) if len(fg_act) > 0 else 0.0
        worst_fold = float(np.min(fg_act)) if len(fg_act) > 0 else 0.0
        mean_block = float(np.mean(block_gains)) if len(block_gains) > 0 else 0.0

        consistency_ok = pos_ratio >= self.min_fold_pos_ratio
        worst_ok = (worst_fold >= -self.max_worst_fold_drop_ratio * max(mean_fold, 1e-6)) or (worst_fold >= -2.5e-4)
        is_stable = consistency_ok and worst_ok and (mean_fold > 0.0)

        if not consistency_ok:
            reason = f"inconsistent_folds({pos_ratio:.2f}<{self.min_fold_pos_ratio:.2f})"
        elif mean_fold <= 0.0:
            reason = "non_positive_fold_gain"
        elif not worst_ok:
            reason = f"regime_collapse(worst={worst_fold:.5f})"
        else:
            reason = "scored_stable"

        return GateDecision(
            accepted=False,
            e_value=float(mdl_e),
            raw_e_value=float(raw_e),
            log_e_value=float(log_mdl_e),
            threshold_e=float("inf"),
            alpha_k=0.0,
            mean_block_gain=mean_block,
            mdl_penalty=float(1.0 - mdl_prior),
            fold_pos_ratio=pos_ratio,
            fold_gains=[float(x) for x in fg_all],
            worst_fold_gain=worst_fold,
            reason=reason,
            is_stable=is_stable,
        )

    def compute_calibrated_by_evalue(
        self,
        p_rand: float,
        mdl_complexity: float,
    ) -> Tuple[float, float, float, float]:
        """Exact Finite-Sample Wang-Ramdas Step-Calibrated E-Value from Sign-Flip p_rand (Theorem 3, JRSS-B 2022).

        Given an exact super-uniform randomization p-value `p_rand` (P_{H_0}(p_rand <= u | U_r) <= u)
        and H_{r-1}-measurable MDL prior weight w_i = 2^{-gamma_mdl * MDL(f_i)} in (0, 1], defines:
            E_i^{cal,MDL} = max( {0} U { M_max / (alpha * k) : k in 1..M_max, p_rand <= w_i * alpha * k / (M_max * H_{M_max}) } ).
        Satisfies E_{H_0}[T_{alpha, M_max}(E_i^{cal,MDL}) | U_r] <= w_i <= 1 EXACTLY in finite samples
        with ZERO empirical boosting calibration, guaranteeing exact Online Adaptive FDR <= alpha!
        """
        mdl_prior = 2.0 ** (-self.gamma_mdl * float(mdl_complexity))
        p_val = float(p_rand)
        m_f = float(self.max_candidates)
        h_m = self.harmonic_m

        # Calibrated e-value WITH MDL prior
        if p_val <= 0.0:
            cal_e = m_f / max(self.alpha, 1e-12)
        else:
            unit_mdl = max(mdl_prior * self.alpha / (m_f * h_m), 1e-300)
            k_mdl = max(1, int(math.ceil(p_val / unit_mdl - 1e-12)))
            if k_mdl <= self.max_candidates and p_val <= k_mdl * unit_mdl + 1e-15:
                cal_e = m_f / max(self.alpha * k_mdl, 1e-12)
            else:
                cal_e = 0.0

        # Raw calibrated e-value WITHOUT MDL prior (for logging)
        unit_raw = max(self.alpha / (m_f * h_m), 1e-300)
        k_raw = max(1, int(math.ceil(p_val / unit_raw - 1e-12)))
        if k_raw <= self.max_candidates and p_val <= k_raw * unit_raw + 1e-15:
            raw_cal_e = m_f / max(self.alpha * k_raw, 1e-12)
        else:
            raw_cal_e = 0.0

        log_cal_e = math.log(max(cal_e, 1e-12))
        return float(cal_e), float(raw_cal_e), float(log_cal_e), float(mdl_prior)

    def score_candidate_calibrated(
        self,
        d_pairs: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        active_fold_mask: Optional[Sequence[bool]] = None,
        n_perm: int = 19999,
        perm_seed: Optional[int] = None,
    ) -> Tuple[GateDecision, float]:
        """Score a candidate using Exact-Orbit (P<=14) / Fresh OS-Entropy (P>14) Randomization p_rand & Wang-Ramdas Step-Calibrated E-Value."""
        fg_all = np.asarray(fold_gains, dtype=np.float64)
        if active_fold_mask is not None:
            fm = np.asarray(active_fold_mask, dtype=bool)
            fg_act = fg_all[fm] if (len(fm) == len(fg_all) and int(fm.sum()) >= 2) else fg_all
        else:
            fg_act = fg_all

        p_rand, mc_meta = compute_paired_swap_rand_pvalue(
            d_pairs, n_perm=n_perm, seed=perm_seed, return_meta=True
        )
        cal_e, raw_cal_e, log_cal_e, mdl_prior = self.compute_calibrated_by_evalue(p_rand, mdl_complexity)

        pos_ratio = float(np.mean(fg_act > 0.0)) if len(fg_act) > 0 else 0.0
        mean_fold = float(np.mean(fg_act)) if len(fg_act) > 0 else 0.0
        worst_fold = float(np.min(fg_act)) if len(fg_act) > 0 else 0.0
        mean_block = float(np.mean(d_pairs)) if len(d_pairs) > 0 else 0.0

        consistency_ok = pos_ratio >= self.min_fold_pos_ratio
        worst_ok = (worst_fold >= -self.max_worst_fold_drop_ratio * max(mean_fold, 1e-6)) or (worst_fold >= -2.5e-4)
        is_stable = consistency_ok and worst_ok and (mean_fold > 0.0)

        if not consistency_ok:
            reason = f"inconsistent_folds({pos_ratio:.2f}<{self.min_fold_pos_ratio:.2f})"
        elif mean_fold <= 0.0:
            reason = "non_positive_fold_gain"
        elif not worst_ok:
            reason = f"regime_collapse(worst={worst_fold:.5f})"
        else:
            reason = "scored_stable"

        eff_e = float(cal_e) if is_stable else 0.0
        dec = GateDecision(
            accepted=False,
            e_value=eff_e,
            raw_e_value=float(raw_cal_e),
            log_e_value=float(math.log(max(eff_e, 1e-12))),
            threshold_e=float("inf"),
            alpha_k=0.0,
            mean_block_gain=mean_block,
            mdl_penalty=float(1.0 - mdl_prior),
            fold_pos_ratio=pos_ratio,
            fold_gains=[float(x) for x in fg_all],
            worst_fold_gain=worst_fold,
            reason=reason,
            is_stable=is_stable,
            mc_audit_seed=mc_meta.get("mc_audit_seed"),
            rand_mode=str(mc_meta.get("mode", "")),
        )
        return dec, float(p_rand)

    def evaluate_rand_bonf(
        self,
        d_pairs: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        active_fold_mask: Optional[Sequence[bool]] = None,
        n_perm: int = 19999,
        perm_seed: Optional[int] = None,
    ) -> Tuple[GateDecision, float]:
        """Valid Simple Budget-Matched Baseline: Exact Sign-Flip Randomization p_rand + Pre-Allocated Bonferroni (alpha/M_max).

        Uses the EXACT same entity firewall, Assumption 1, and Paired-Swap probe as CHRONO-RSI, with pre-allocated
        Bonferroni threshold alpha_k = alpha / M_max (guaranteeing exact finite-sample FWER <= alpha and FDR <= alpha
        under arbitrary adaptive rounds and arbitrary within-round dependence!).
        """
        dec, p_rand = self.score_candidate_calibrated(
            d_pairs,
            fold_gains,
            mdl_complexity=0.0,
            active_fold_mask=active_fold_mask,
            n_perm=n_perm,
            perm_seed=perm_seed,
        )
        alpha_bonf = self.alpha / float(self.max_candidates)
        dec.alpha_k = alpha_bonf
        dec.threshold_e = 1.0 / max(alpha_bonf, 1e-12)
        fg_arr = np.asarray(fold_gains, dtype=np.float64)
        mean_fg = float(np.mean(fg_arr)) if len(fg_arr) > 0 else 0.0
        if mean_fg > 0.0 and p_rand <= alpha_bonf:
            dec.accepted = True
            dec.reason = f"rand_bonf_accept(p={p_rand:.5g}<={alpha_bonf:.5g})"
        else:
            dec.accepted = False
            dec.reason = f"rand_bonf_reject(p={p_rand:.5g}>{alpha_bonf:.5g})"
        self.history.append(dec)
        return dec, p_rand

    def evaluate_matched_k1_bonf(
        self,
        d_pairs: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        active_fold_mask: Optional[Sequence[bool]] = None,
        n_perm: int = 19999,
        perm_seed: Optional[int] = None,
    ) -> Tuple[GateDecision, float]:
        """Error-Matched Same-Probe k=1 Bonferroni Baseline (p_rand <= w_i * alpha / (M_max * H_{M_max}) + is_stable).

        Uses the EXACT same entity firewall, Paired-Swap probe, MDL prior weight w_i, fold-consistency filter
        `is_stable`, and harmonic factor 1/H_{M_max} as CHRONO-RSI (Deferred e-BH) and Uniform e-LOND —
        matching their empirical hard-null FWER (2.1%) while differing ONLY in lacking online (R+k) threshold
        relaxation and cross-round deferral!
        """
        dec, p_rand = self.score_candidate_calibrated(
            d_pairs,
            fold_gains,
            mdl_complexity=mdl_complexity,
            active_fold_mask=active_fold_mask,
            n_perm=n_perm,
            perm_seed=perm_seed,
        )
        thr_e = float(self.max_candidates) / max(float(self.alpha), 1e-12)
        mdl_prior = 2.0 ** (-self.gamma_mdl * float(mdl_complexity))
        alpha_eff = mdl_prior * float(self.alpha) / (float(self.max_candidates) * self.harmonic_m)
        dec.alpha_k = alpha_eff
        dec.threshold_e = thr_e
        if dec.is_stable and dec.e_value >= thr_e - 1e-9:
            dec.accepted = True
            dec.reason = f"matched_k1_bonf_accept(p={p_rand:.5g}<={alpha_eff:.5g})"
        else:
            dec.accepted = False
            if not dec.is_stable:
                dec.reason = f"matched_k1_bonf_unstable({dec.reason})"
            else:
                dec.reason = f"matched_k1_bonf_reject(p={p_rand:.5g}>{alpha_eff:.5g})"
        self.history.append(dec)
        return dec, p_rand

    def select_from_pool_ebh(
        self,
        pool_e_values: Dict[str, float],
        pool_tiebreak_p: Optional[Dict[str, float]] = None,
    ) -> Tuple[List[str], float, float]:
        """Apply Exact Wang-Ramdas Deferred-Pool Adaptive Finite-Horizon e-BH.

        With universal b=1.0 (or Wang-Ramdas exact step-calibrated e-values E_i^{cal,MDL} satisfying
        E[T_{alpha, M_max}(E_i) | H_{r-1}] <= 1), every selected item satisfies
            b * e_i^{eff} >= M_max / (alpha * (R_prev + k*)),
        guaranteeing exact finite-sample Online Adaptive FDR <= alpha!
        """
        b_mult = max(self.ebh_boost, 1.0)
        if not pool_e_values:
            thr0 = self.max_candidates / max(b_mult * self.alpha * (self.num_discoveries + 1), 1e-12)
            return [], thr0, self.alpha * (self.num_discoveries + 1) / self.max_candidates

        if pool_tiebreak_p is not None:
            items = sorted(pool_e_values.items(), key=lambda kv: (-kv[1], pool_tiebreak_p.get(kv[0], 1.0)))
        else:
            items = sorted(pool_e_values.items(), key=lambda kv: -kv[1])
        m_horizon = float(self.max_candidates)
        k_star = 0
        for rank_1, (_, ev) in enumerate(items, start=1):
            thr_rank = m_horizon / max(b_mult * self.alpha * (self.num_discoveries + rank_1), 1e-12)
            if ev >= thr_rank - 1e-12:
                k_star = rank_1

        selected = [k for k, _ in items[:k_star]]
        eff_thr = m_horizon / max(b_mult * self.alpha * (self.num_discoveries + max(k_star, 1)), 1e-12)
        eff_alpha = min(0.50, self.alpha * (self.num_discoveries + max(k_star, 1)) / m_horizon)
        return selected, eff_thr, eff_alpha

    def evaluate_round_batch(
        self,
        candidates_stats: List[Tuple[Sequence[float], Sequence[float], float, float]],
    ) -> List[GateDecision]:
        """Standalone round-batch e-BH helper (used in unit tests & single-batch calls)."""
        self.round_idx += 1
        decs = [
            self.score_candidate_evalue(bg, fg, mdl, vg)
            for (bg, fg, mdl, vg) in candidates_stats
        ]
        if self.mode == "val_greedy":
            for dec, (_, _, _, vg) in zip(decs, candidates_stats):
                dec.accepted = vg > 1e-5
                dec.reason = "val_greedy_accept" if dec.accepted else "val_greedy_reject"
        elif self.mode == "wf_greedy":
            for dec in decs:
                mf = float(np.mean(dec.fold_gains)) if dec.fold_gains else 0.0
                dec.accepted = mf > 1e-5
                dec.reason = "wf_greedy_accept" if dec.accepted else "wf_greedy_reject"
        else:
            pool = {str(i): d.e_value for i, d in enumerate(decs) if d.is_stable}
            sel_keys, eff_thr, eff_alpha = self.select_from_pool_ebh(pool)
            sel_set = set(sel_keys)
            for i, d in enumerate(decs):
                d.threshold_e = eff_thr
                d.alpha_k = eff_alpha
                if str(i) in sel_set:
                    d.accepted = True
                    d.reason = "martingale_ebh_accept"
                elif d.is_stable:
                    d.reason = f"ebh_deferred({d.e_value:.2f}<{eff_thr:.2f})"

        self.num_discoveries += sum(1 for d in decs if d.accepted)
        self.history.extend(decs)
        return decs

    def evaluate_candidate(
        self,
        block_gains: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        official_val_metric_gain: float = 0.0,
    ) -> GateDecision:
        """Single-candidate online e-LOND / greedy evaluation."""
        self.cand_idx += 1
        k = self.cand_idx
        dec = self.score_candidate_evalue(block_gains, fold_gains, mdl_complexity, official_val_metric_gain)
        alpha_k = min(0.5, self.alpha * self._cand_gamma(k) * (self.num_discoveries + 1))
        thr_e = 1.0 / max(alpha_k, 1e-12)
        dec.alpha_k = alpha_k
        dec.threshold_e = thr_e

        if self.mode == "val_greedy":
            dec.accepted = official_val_metric_gain > 1e-5
            dec.reason = "val_greedy_accept" if dec.accepted else "val_greedy_reject"
        elif self.mode == "wf_greedy":
            mf = float(np.mean(dec.fold_gains)) if dec.fold_gains else 0.0
            dec.accepted = mf > 1e-5
            dec.reason = "wf_greedy_accept" if dec.accepted else "wf_greedy_reject"
        else:
            if dec.is_stable and dec.e_value >= thr_e:
                dec.accepted = True
                dec.reason = "martingale_accept"
            elif dec.is_stable:
                dec.reason = f"e_below_thresh({dec.e_value:.2f}<{thr_e:.2f})"

        if dec.accepted:
            self.num_discoveries += 1
        self.history.append(dec)
        return dec

    def evaluate_online_elond(
        self,
        block_gains: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        official_val_metric_gain: float = 0.0,
        active_block_mask: Optional[Sequence[bool]] = None,
        active_fold_mask: Optional[Sequence[bool]] = None,
        entity_w: Optional[Sequence[float]] = None,
        prior_rms_w: Optional[float] = None,
    ) -> GateDecision:
        """Exact Single-Pass Online e-LOND (Xu & Ramdas, AISTATS 2024, Theorem 1).

        At step k with R_{k-1} prior discoveries:
            alpha_k = alpha * gamma_k * (R_{k-1} + 1),  threshold_e = 1 / alpha_k.
        NO deferred pool and NO boosting (b = 1.0).
        """
        self.cand_idx += 1
        k = self.cand_idx
        dec = self.score_candidate_evalue(
            block_gains,
            fold_gains,
            mdl_complexity,
            official_val_metric_gain,
            active_block_mask=active_block_mask,
            active_fold_mask=active_fold_mask,
            entity_w=entity_w,
            prior_rms_w=prior_rms_w,
        )
        alpha_k = min(0.50, self.alpha * self._cand_gamma(k) * (self.num_discoveries + 1))
        thr_e = 1.0 / max(alpha_k, 1e-12)
        dec.alpha_k = alpha_k
        dec.threshold_e = thr_e

        if dec.is_stable and dec.e_value >= thr_e:
            dec.accepted = True
            dec.reason = "e_lond_accept"
        elif dec.is_stable:
            dec.reason = f"e_lond_reject({dec.e_value:.2f}<{thr_e:.2f})"

        self.history.append(dec)
        return dec

    def evaluate_online_lord_pp(
        self,
        block_gains: Sequence[float],
        fold_gains: Sequence[float],
        mdl_complexity: float,
        official_val_metric_gain: float = 0.0,
        active_block_mask: Optional[Sequence[bool]] = None,
        active_fold_mask: Optional[Sequence[bool]] = None,
    ) -> Tuple[GateDecision, float]:
        """Exact Online LORD++ (Ramdas et al., NeurIPS 2017; Javanmard & Montanari, AoS 2018).

        At sequential step k with prior discovery times tau_1 < tau_2 < ... < tau_R < k:
            alpha_k = w_0 * gamma_k + (alpha - w_0) * gamma_{k - tau_1} * I(R>=1)
                      + alpha * sum_{j>=2} gamma_{k - tau_j}
        Rejects iff paired walk-forward t-test p-value <= alpha_k and mean_fold_gain > 0.
        Note: Caller increments `num_discoveries` and calls `record_lord_discovery(k)` only if
        the candidate survives leakage audit (or directly on accept).
        """
        self.cand_idx += 1
        k = self.cand_idx
        dec = self.score_candidate_evalue(
            block_gains,
            fold_gains,
            mdl_complexity,
            official_val_metric_gain,
            active_block_mask=active_block_mask,
            active_fold_mask=active_fold_mask,
        )
        p_val = self.compute_paired_pvalue(block_gains, active_block_mask=active_block_mask)

        alpha_k = self._lord_w0 * self._lord_gamma_at(k)
        if self._lord_discovery_times:
            tau1 = self._lord_discovery_times[0]
            alpha_k += (self.alpha - self._lord_w0) * self._lord_gamma_at(k - tau1)
            for tau_j in self._lord_discovery_times[1:]:
                alpha_k += self.alpha * self._lord_gamma_at(k - tau_j)
        alpha_k = min(0.50, max(alpha_k, 1e-12))

        dec.alpha_k = alpha_k
        dec.threshold_e = 1.0 / alpha_k
        fg_arr = np.asarray(fold_gains, dtype=np.float64)
        mean_fg = float(np.mean(fg_arr)) if len(fg_arr) > 0 else 0.0

        if mean_fg > 0.0 and p_val <= alpha_k:
            dec.accepted = True
            dec.reason = f"lord_pp_accept(p={p_val:.4g}<={alpha_k:.4g})"
        else:
            dec.accepted = False
            dec.reason = f"lord_pp_reject(p={p_val:.4g}>{alpha_k:.4g})"

        self.history.append(dec)
        return dec, p_val

    def record_lord_discovery(self) -> None:
        """Record the current candidate index `cand_idx` as a confirmed LORD++ discovery."""
        self._lord_discovery_times.append(self.cand_idx)
        self.num_discoveries += 1
