#!/usr/bin/env python3
"""Shared evaluation utilities for RG-73 four-part gate:
  1. Metrics (PR-AUC, ROC-AUC, Recall@1%FPR, Recall@5%FPR, Brier)
  2. Paired chronological block-bootstrap 95% CI for delta PR-AUC and delta ROC-AUC
  3. Degree/time-matched permutation helper
"""
from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    idx = np.where(fpr <= max_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    yy = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "pr_auc": round(float(average_precision_score(yy, p)), 6),
        "roc_auc": round(float(roc_auc_score(yy, p)), 6),
        "recall_at_1pct_fpr": round(recall_at_fpr(yy, p, 0.01), 6),
        "recall_at_5pct_fpr": round(recall_at_fpr(yy, p, 0.05), 6),
        "brier": round(float(brier_score_loss(yy, p)), 6),
        "n": int(len(yy)),
        "n_pos": int(yy.sum()),
    }


def _prep_weighted(p: np.ndarray, y: np.ndarray, blocks: np.ndarray, nb: int):
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(-p, kind="stable")
    s = p[order]
    gid = np.cumsum(np.r_[True, s[1:] != s[:-1]]) - 1
    G = int(gid[-1] + 1)
    blk = blocks[order]
    lab = (y[order] == 1).astype(np.float64)
    key = gid * nb + blk
    cnt = np.bincount(key, minlength=G * nb).reshape(G, nb).astype(np.float64)
    fr = np.bincount(key, weights=lab, minlength=G * nb).reshape(G, nb)
    return cnt, fr


def _ap_roc_weighted(cnt: np.ndarray, fr: np.ndarray, mult: np.ndarray) -> Tuple[float, float]:
    tp = fr @ mult
    tot = cnt @ mult
    fp = tot - tp
    P = float(tp.sum())
    N = float(fp.sum())
    if P <= 0 or N <= 0:
        return np.nan, np.nan
    cum_tp = np.cumsum(tp)
    cum_tot = np.cumsum(tot)
    cum_fp = np.cumsum(fp)
    # Exact average_precision_score for grouped ties:
    # sklearn computes sum( (R_k - R_{k-1}) * P_k ) where R_k = cum_tp_k / P, P_k = cum_tp_k / cum_tot_k
    nz = tot > 0
    ap = float(np.sum((tp[nz] / P) * (cum_tp[nz] / cum_tot[nz])))
    # Exact ROC-AUC with tie trapezoid
    prev_fp = np.r_[0.0, cum_fp[:-1]]
    prev_tp = np.r_[0.0, cum_tp[:-1]]
    roc = float(np.sum((cum_fp - prev_fp) * (cum_tp + prev_tp) * 0.5) / (P * N))
    return ap, roc


def paired_block_bootstrap(
    y_true: np.ndarray,
    p_base: np.ndarray,
    p_cand: np.ndarray,
    n_blocks: int = 50,
    n_boot: int = 500,
    seed: int = 20261228,
) -> Dict[str, Dict[str, float]]:
    """Paired chronological block-bootstrap 95% CI for delta (cand - base) PR-AUC and ROC-AUC."""
    y = np.asarray(y_true, dtype=np.int64)
    n = len(y)
    nb = min(n_blocks, max(5, n // 20))
    blocks = np.minimum(nb - 1, (np.arange(n) * nb) // n).astype(np.int64)

    cnt_b, fr_b = _prep_weighted(p_base, y, blocks, nb)
    cnt_c, fr_c = _prep_weighted(p_cand, y, blocks, nb)

    rng = np.random.default_rng(seed)
    d_pr = np.empty(n_boot, dtype=np.float64)
    d_roc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pick = rng.integers(0, nb, size=nb)
        mult = np.bincount(pick, minlength=nb).astype(np.float64)
        ap_b, roc_b = _ap_roc_weighted(cnt_b, fr_b, mult)
        ap_c, roc_c = _ap_roc_weighted(cnt_c, fr_c, mult)
        d_pr[b] = ap_c - ap_b
        d_roc[b] = roc_c - roc_b

    d_pr = d_pr[~np.isnan(d_pr)]
    d_roc = d_roc[~np.isnan(d_roc)]
    obs_pr = float(average_precision_score(y, p_cand) - average_precision_score(y, p_base))
    obs_roc = float(roc_auc_score(y, p_cand) - roc_auc_score(y, p_base))
    return {
        "pr_auc_delta": {
            "observed": round(obs_pr, 6),
            "boot_mean": round(float(np.mean(d_pr)), 6),
            "ci95_low": round(float(np.percentile(d_pr, 2.5)), 6),
            "ci95_high": round(float(np.percentile(d_pr, 97.5)), 6),
            "pass_ci_gt_0": bool(np.percentile(d_pr, 2.5) > 0.0),
        },
        "roc_auc_delta": {
            "observed": round(obs_roc, 6),
            "boot_mean": round(float(np.mean(d_roc)), 6),
            "ci95_low": round(float(np.percentile(d_roc, 2.5)), 6),
            "ci95_high": round(float(np.percentile(d_roc, 97.5)), 6),
            "pass_ci_gt_0": bool(np.percentile(d_roc, 2.5) > 0.0),
        },
        "n_blocks": int(nb),
        "n_boot": int(len(d_pr)),
    }


def permute_within_time_degree_strata(
    values: np.ndarray,
    timestamps: np.ndarray,
    degrees: np.ndarray,
    n_time_bins: int = 20,
    n_deg_bins: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Permute rows of `values` strictly within (time_bin, degree_bin) strata."""
    rng = np.random.default_rng(seed)
    n = len(values)
    out = values.copy()
    t_edges = np.quantile(timestamps, np.linspace(0, 1, n_time_bins + 1))
    t_bin = np.clip(np.searchsorted(t_edges[1:-1], timestamps, side="right"), 0, n_time_bins - 1)
    d_edges = np.quantile(degrees, np.linspace(0, 1, n_deg_bins + 1))
    d_bin = np.clip(np.searchsorted(d_edges[1:-1], degrees, side="right"), 0, n_deg_bins - 1)
    strata = t_bin * n_deg_bins + d_bin
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        if len(idx) > 1:
            perm = rng.permutation(idx)
            out[idx] = values[perm]
    return out
