#!/usr/bin/env python3
"""Unified leak-free bank-terms evaluation and CalmPeriodGuard verification module (RG-80)."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score

import importlib.util as _ilu
REPO_SRC = str(paths.SRC_DIR)
try:
    if REPO_SRC not in sys.path:
        sys.path.insert(0, REPO_SRC)
    from hybrid_fraud.models.calm_guard import CalmGuardConfig, CalmPeriodGuard  # noqa: E402
except ModuleNotFoundError:
    _s = _ilu.spec_from_file_location("rg80_calm_guard", REPO_SRC + "/hybrid_fraud/models/calm_guard.py")
    _m = _ilu.module_from_spec(_s)
    sys.modules["rg80_calm_guard"] = _m
    # calm_guard.py has a relative import from .rbgnn_plus; bind package to existing hybrid_fraud.models
    _m.__package__ = "hybrid_fraud.models"
    _s.loader.exec_module(_m)
    CalmGuardConfig = _m.CalmGuardConfig
    CalmPeriodGuard = _m.CalmPeriodGuard


def topk_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Deterministic top-k boolean mask using mergesort tie-breaking."""
    n = len(scores)
    k = max(1, min(int(k), n))
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="mergesort")
    m = np.zeros(n, dtype=bool)
    m[order[:k]] = True
    return m


def _frauds_at_fa_budget(
    y_te: np.ndarray,
    s_te: np.ndarray,
    subset_mask: Optional[np.ndarray],
    fa_budget: int,
) -> int:
    """Maximum frauds caught across all test rows while keeping false alarms
    in `subset_mask` (or all test rows if None) <= fa_budget.

    Uses strict threshold cut just above the (fa_budget + 1)-th highest normal score
    in the target subset (same rule as RG-79).
    """
    y = np.asarray(y_te, dtype=np.int32)
    s = np.asarray(s_te, dtype=np.float64)
    if subset_mask is None:
        norm_scores = s[y == 0]
    else:
        norm_scores = s[subset_mask & (y == 0)]
    if len(norm_scores) == 0:
        return int((y == 1).sum())
    order = np.sort(norm_scores)[::-1]
    b = max(0, int(fa_budget))
    if b >= len(order):
        return int((y == 1).sum())
    cut = float(order[b])
    return int(((s > cut) & (y == 1)).sum())


def make_chronological_regime_masks(
    y_te: np.ndarray,
    t_te: np.ndarray,
    n_bins: int = 5,
    n_quiet_bins: int = 1,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """Split chronological test set into n_bins equal-size chronological bins,
    returning (calmest_mask, peak_mask, bin_summaries)."""
    n = len(y_te)
    edges = np.linspace(0, n, n_bins + 1, dtype=int)
    bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = int(edges[i]), int(edges[i + 1])
        yi = y_te[lo:hi]
        ti = t_te[lo:hi]
        n_pos = int((yi == 1).sum())
        n_tot = int(len(yi))
        bins.append({
            "bin": i,
            "lo": lo,
            "hi": hi,
            "n": n_tot,
            "n_pos": n_pos,
            "rate": float(n_pos / max(1, n_tot)),
            "t_min": float(ti.min()) if n_tot > 0 else 0.0,
            "t_max": float(ti.max()) if n_tot > 0 else 0.0,
        })
    order_by_rate = sorted(range(n_bins), key=lambda i: (bins[i]["rate"], i))
    quiet_ids = set(order_by_rate[:n_quiet_bins])
    peak_id = order_by_rate[-1]

    calm_mask = np.zeros(n, dtype=bool)
    peak_mask = np.zeros(n, dtype=bool)
    for i in range(n_bins):
        lo, hi = bins[i]["lo"], bins[i]["hi"]
        if i in quiet_ids:
            calm_mask[lo:hi] = True
        if i == peak_id:
            peak_mask[lo:hi] = True
    return calm_mask, peak_mask, bins


def verify_guard_causality(
    guard: CalmPeriodGuard,
    p_lgbm_seq: np.ndarray,
    p_gru_seq: np.ndarray,
    probe_indices: Sequence[int],
    seed: int = 12345,
) -> Dict[str, Any]:
    """Leak Gate 2: verify wave signal(t) uses nothing at/after t, and gated score(t)
    uses nothing strictly after t."""
    rng = np.random.default_rng(seed)
    pl = np.asarray(p_lgbm_seq, dtype=np.float64)
    pg = np.asarray(p_gru_seq, dtype=np.float64)
    n = len(pl)
    s_orig, _, sig_orig = guard.score(pl, pg, return_details=True)

    max_sig_delta = 0.0
    max_score_delta = 0.0
    tested = []
    for t in probe_indices:
        t = int(t)
        if t <= 0 or t >= n - 1:
            continue
        tested.append(t)
        # Perturb at and after t -> wave signal at t must not change
        pg_p = pg.copy()
        pg_p[t:] = rng.uniform(0.0, 1.0, size=n - t)
        sig_p = guard.compute_wave_signal(pg_p)
        max_sig_delta = max(max_sig_delta, float(abs(sig_p[t] - sig_orig[t])))

        # Perturb strictly after t -> gated score at t must not change
        pl_p2 = pl.copy()
        pg_p2 = pg.copy()
        pl_p2[t + 1:] = rng.uniform(0.0, 1.0, size=n - t - 1)
        pg_p2[t + 1:] = rng.uniform(0.0, 1.0, size=n - t - 1)
        s_p2 = guard.score(pl_p2, pg_p2)
        max_score_delta = max(max_score_delta, float(abs(s_p2[t] - s_orig[t])))

    return {
        "gate2_pass": bool(max_sig_delta == 0.0 and max_score_delta == 0.0),
        "max_wave_signal_delta": max_sig_delta,
        "max_gated_score_delta": max_score_delta,
        "n_probes": len(tested),
    }


def summarize_vals(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def score_model_seeds(
    seeds: Sequence[int],
    val_scores_list: Sequence[np.ndarray],
    te_scores_list: Sequence[np.ndarray],
    y_te: np.ndarray,
    calm_mask: np.ndarray,
    peak_mask: np.ndarray,
    lgbm_ref_overall_fa: int,
    lgbm_ref_calm_fa: int,
) -> Dict[str, Any]:
    """Compute all unified bank-terms metrics across seeds."""
    y = np.asarray(y_te, dtype=np.int32)
    n_te = len(y)
    n_pos = int((y == 1).sum())
    n_norm = int((y == 0).sum())
    k5 = max(1, int(round(0.05 * n_te)))

    y_calm = y[calm_mask]
    n_calm_norm = int((y_calm == 0).sum())
    peak_fraud_idx = np.where(peak_mask & (y == 1))[0][:25]
    n_peak_first = len(peak_fraud_idx)

    per_seed: List[Dict[str, Any]] = []
    for seed, s_val, s_te in zip(seeds, val_scores_list, te_scores_list):
        sv = np.asarray(s_val, dtype=np.float64)
        st = np.asarray(s_te, dtype=np.float64)

        # 1. Top-5% alert budget
        m5 = topk_mask(st, k5)
        c5 = int(y[m5].sum())
        fa5 = int(k5 - c5)
        per100 = 100.0 * c5 / k5
        share_all_pct = 100.0 * c5 / max(1, n_pos)

        # 2. Operational validation 95th-percentile threshold
        th_val = float(np.quantile(sv, 0.95))
        al = st >= th_val
        op_caught = int((al & (y == 1)).sum())
        op_fa = int((al & (y == 0)).sum())
        overall_fa_per_1k = 1000.0 * op_fa / max(1, n_norm)

        calm_fa = int((al[calm_mask] & (y_calm == 0)).sum())
        calm_fa_per_1k = 1000.0 * calm_fa / max(1, n_calm_norm)

        # 3. Fixed FA budget equal to LightGBM's
        caught_at_lgbm_overall_fa = _frauds_at_fa_budget(y, st, None, lgbm_ref_overall_fa)
        caught_at_lgbm_calm_fa = _frauds_at_fa_budget(y, st, calm_mask, lgbm_ref_calm_fa)

        # 4. Peak / surge first-25 reaction
        first25 = int(al[peak_fraud_idx].sum()) if n_peak_first > 0 else 0

        # 5. Secondary: PR-AUC
        pr_auc = float(average_precision_score(y, st))

        per_seed.append({
            "seed": int(seed),
            "top5_alerts": k5,
            "top5_frauds_caught": c5,
            "top5_false_alarms": fa5,
            "top5_frauds_per_100_alerts": per100,
            "top5_share_of_all_frauds_pct": share_all_pct,
            "val95_alerts": int(al.sum()),
            "val95_frauds_caught": op_caught,
            "val95_overall_fa_count": op_fa,
            "overall_fa_per_1k_normal": overall_fa_per_1k,
            "val95_calm_fa_count": calm_fa,
            "calm_fa_per_1k_normal": calm_fa_per_1k,
            "frauds_caught_at_lgbm_overall_fa": caught_at_lgbm_overall_fa,
            "frauds_caught_at_lgbm_calm_fa": caught_at_lgbm_calm_fa,
            "first25_peak_frauds_caught": first25,
            "first25_peak_denom": n_peak_first,
            "pr_auc": pr_auc,
        })

    metric_keys = [
        "top5_frauds_caught",
        "top5_frauds_per_100_alerts",
        "top5_share_of_all_frauds_pct",
        "overall_fa_per_1k_normal",
        "calm_fa_per_1k_normal",
        "val95_overall_fa_count",
        "val95_calm_fa_count",
        "frauds_caught_at_lgbm_overall_fa",
        "frauds_caught_at_lgbm_calm_fa",
        "first25_peak_frauds_caught",
        "pr_auc",
    ]
    summary = {k: summarize_vals([r[k] for r in per_seed]) for k in metric_keys}
    return {
        "n_seeds": len(per_seed),
        "top5_alerts": k5,
        "test_n": n_te,
        "test_frauds": n_pos,
        "test_normal": n_norm,
        "calm_normal": n_calm_norm,
        "lgbm_ref_overall_fa": int(lgbm_ref_overall_fa),
        "lgbm_ref_calm_fa": int(lgbm_ref_calm_fa),
        "summary": summary,
        "per_seed": per_seed,
    }


def count_seed_wins(
    cand_res: Dict[str, Any],
    ref_res: Dict[str, Any],
    metric: str = "top5_frauds_caught",
    higher_is_better: bool = True,
) -> Dict[str, int]:
    """Count seed-by-seed wins of cand vs ref. If ref has 1 seed, compare every cand seed to ref[0]."""
    c_rows = cand_res["per_seed"]
    r_rows = ref_res["per_seed"]
    wins = ties = losses = 0
    for i, cr in enumerate(c_rows):
        rr = r_rows[i] if len(r_rows) == len(c_rows) else r_rows[0]
        cv, rv = float(cr[metric]), float(rr[metric])
        if abs(cv - rv) <= 1e-12:
            ties += 1
        elif (cv > rv) if higher_is_better else (cv < rv):
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "ties": ties, "losses": losses, "total": len(c_rows)}
