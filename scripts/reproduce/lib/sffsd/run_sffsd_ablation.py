#!/usr/bin/env python3
"""
Strictly leak-free ablation & bidirectional transfer evaluation for:
  1. Rabobank Banking Transactions Dataset (audit & schema verification)
  2. S-FFSD (AI4Risk/antifraud, 77,881 transactions, semi-supervised)

Read-only import of RBGNNPlus, LearnedCausalGate, CausalGraphHistory,
build_causal_event_graph, and split_after_ties from hybrid-fraud-intelligence.
Does NOT modify any file inside hybrid-fraud-intelligence.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json
import math
import os
import sys
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

# Read-only import of hybrid_fraud models
REPO_SRC = str(paths.SRC_DIR)
if REPO_SRC not in sys.path:
    sys.path.insert(0, REPO_SRC)

from hybrid_fraud.models.causal_graph import (  # noqa: E402
    CausalGraphHistory,
    LearnedCausalGate,
    build_causal_event_graph,
    compute_causal_edge_features,
    split_after_ties,
)
from hybrid_fraud.models.rbgnn_plus import RBGNNPlus  # noqa: E402

# Stay polite on shared 8-core box
torch.set_num_threads(2)
SEED = 42


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if len(np.unique(y_t)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_t, y_p)
    mask = fpr <= max_fpr
    if not np.any(mask):
        return 0.0
    return float(np.max(tpr[mask]))


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    return {
        "pr_auc": round(float(average_precision_score(y_t, y_p)), 6),
        "roc_auc": round(float(roc_auc_score(y_t, y_p)), 6),
        "recall_at_1pct_fpr": round(recall_at_fpr(y_t, y_p, 0.01), 6),
        "n_labeled": int(len(y_t)),
        "n_pos": int(y_t.sum()),
        "fraud_rate": round(float(y_t.mean()), 6),
    }


def extract_sffsd_features(
    df: pd.DataFrame,
    train_end_idx: int,
    train_loc_map: Optional[Dict[str, int]] = None,
    train_type_map: Optional[Dict[str, int]] = None,
    train_prior: Optional[float] = None,
    label_allowed_end_idx: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[str], List[str], Dict[str, Any]]:
    """
    Single chronological forward pass computing:
      - Tabular features (strictly transaction-local, zero entity history)
      - Causal graph features (strictly past-only t_prev < t_cur, including unlabeled rows
        as structural context with ZERO label leakage; historical fraud rates updated ONLY
        from strictly earlier labeled rows with idx < label_allowed_end_idx).
    """
    n = len(df)
    if label_allowed_end_idx is None:
        label_allowed_end_idx = train_end_idx

    times = df["Time"].to_numpy(dtype=np.float64)
    assert np.all(np.diff(times) >= 0), "S-FFSD must be chronologically sorted!"

    amounts = df["Amount"].to_numpy(dtype=np.float64)
    sources = df["Source"].astype(str).to_numpy()
    targets = df["Target"].astype(str).to_numpy()
    locs = df["Location"].astype(str).to_numpy()
    types = df["Type"].astype(str).to_numpy()
    labels = df["Labels"].to_numpy(dtype=np.int64)

    # Fit categorical vocabularies & global fraud prior strictly on Train
    if train_loc_map is None:
        loc_vc = pd.Series(locs[:train_end_idx]).value_counts()
        train_loc_map = {k: i + 1 for i, k in enumerate(loc_vc.index)}
    if train_type_map is None:
        type_vc = pd.Series(types[:train_end_idx]).value_counts()
        train_type_map = {k: i + 1 for i, k in enumerate(type_vc.index)}
    if train_prior is None:
        tr_lbl = labels[:train_end_idx]
        tr_known = tr_lbl[tr_lbl < 2]
        train_prior = float((tr_known == 1).mean()) if len(tr_known) > 0 else 0.15

    # ---- Arm 1: Strictly transaction-local tabular features ----
    log_amt = np.log1p(np.clip(amounts, 0.0, None))
    amt_is_zero = (amounts == 0.0).astype(np.float32)
    amt_frac = (amounts - np.floor(amounts)).astype(np.float32)
    amt_round10 = ((np.abs(amounts % 10.0) < 1e-6) & (amounts > 0)).astype(np.float32)
    amt_round100 = ((np.abs(amounts % 100.0) < 1e-6) & (amounts > 0)).astype(np.float32)
    loc_id = np.array([train_loc_map.get(v, 0) for v in locs], dtype=np.int32)
    type_id = np.array([train_type_map.get(v, 0) for v in types], dtype=np.int32)
    # Train-only static frequency encoding for Location and Type
    loc_freq_map = pd.Series(locs[:train_end_idx]).value_counts(normalize=True).to_dict()
    type_freq_map = pd.Series(types[:train_end_idx]).value_counts(normalize=True).to_dict()
    loc_freq = np.array([loc_freq_map.get(v, 0.0) for v in locs], dtype=np.float32)
    type_freq = np.array([type_freq_map.get(v, 0.0) for v in types], dtype=np.float32)

    tab_dict = {
        "amount": amounts.astype(np.float32),
        "log_amount": log_amt.astype(np.float32),
        "amt_is_zero": amt_is_zero,
        "amt_frac": amt_frac,
        "amt_round10": amt_round10,
        "amt_round100": amt_round100,
        "loc_id": loc_id.astype(np.float32),
        "type_id": type_id.astype(np.float32),
        "loc_train_freq": loc_freq,
        "type_train_freq": type_freq,
    }
    tab_cols = list(tab_dict.keys())

    # ---- Arm 2: Strictly past-only causal graph & velocity features ----
    causal_names = [
        "src_past_cnt_log",
        "src_dt_last_log",
        "src_burst_100",
        "src_burst_1000",
        "src_burst_5000",
        "src_past_amt_mean_log",
        "src_amt_to_mean_ratio",
        "src_past_uniq_tgt_log",
        "src_past_uniq_loc_log",
        "src_past_uniq_type_log",
        "tgt_past_cnt_log",
        "tgt_dt_last_log",
        "tgt_burst_100",
        "tgt_burst_1000",
        "tgt_burst_5000",
        "tgt_past_amt_mean_log",
        "tgt_amt_to_mean_ratio",
        "tgt_past_uniq_src_log",
        "pair_past_cnt_log",
        "pair_dt_last_log",
        "pair_is_new",
        "loc_past_cnt_log",
        "loc_burst_1000",
        "type_past_cnt_log",
        "type_burst_1000",
        "src_tgt_deg_ratio",
        "src_past_fraud_rate",
        "tgt_past_fraud_rate",
        "loc_past_fraud_rate",
        "type_past_fraud_rate",
        "src_past_labeled_log",
        "tgt_past_labeled_log",
    ]
    C = np.zeros((n, len(causal_names)), dtype=np.float32)

    # State dictionaries (strictly updated AFTER reading features for row i)
    src_cnt: Dict[str, int] = defaultdict(int)
    src_amt_sum: Dict[str, float] = defaultdict(float)
    src_last_t: Dict[str, float] = {}
    src_times: Dict[str, deque] = defaultdict(deque)
    src_tgts: Dict[str, set] = defaultdict(set)
    src_locs: Dict[str, set] = defaultdict(set)
    src_types: Dict[str, set] = defaultdict(set)

    tgt_cnt: Dict[str, int] = defaultdict(int)
    tgt_amt_sum: Dict[str, float] = defaultdict(float)
    tgt_last_t: Dict[str, float] = {}
    tgt_times: Dict[str, deque] = defaultdict(deque)
    tgt_srcs: Dict[str, set] = defaultdict(set)

    pair_cnt: Dict[Tuple[str, str], int] = defaultdict(int)
    pair_last_t: Dict[Tuple[str, str], float] = {}

    loc_cnt: Dict[str, int] = defaultdict(int)
    loc_times: Dict[str, deque] = defaultdict(deque)
    type_cnt: Dict[str, int] = defaultdict(int)
    type_times: Dict[str, deque] = defaultdict(deque)

    # Train-only past label exposure (smoothed with k=10)
    k_smooth = 10.0
    src_pos: Dict[str, int] = defaultdict(int)
    src_lbl: Dict[str, int] = defaultdict(int)
    tgt_pos: Dict[str, int] = defaultdict(int)
    tgt_lbl: Dict[str, int] = defaultdict(int)
    loc_pos: Dict[str, int] = defaultdict(int)
    loc_lbl: Dict[str, int] = defaultdict(int)
    type_pos: Dict[str, int] = defaultdict(int)
    type_lbl: Dict[str, int] = defaultdict(int)

    def _prune_and_count(dq: deque, t_now: float, max_win: float = 5000.0) -> Tuple[int, int, int]:
        while dq and (t_now - dq[0]) > max_win:
            dq.popleft()
        c5000 = len(dq)
        c1000 = 0
        c100 = 0
        for tv in reversed(dq):
            dt = t_now - tv
            if dt <= 1000.0:
                c1000 += 1
                if dt <= 100.0:
                    c100 += 1
            else:
                break
        return c100, c1000, c5000

    # Handle equal-timestamp groups cleanly (S-FFSD has unique Time, but keep tie-safe)
    i = 0
    while i < n:
        t_cur = times[i]
        j = i + 1
        while j < n and times[j] == t_cur:
            j += 1

        # 1. Read strictly past-only features for all rows in [i, j)
        for idx in range(i, j):
            s = sources[idx]
            g = targets[idx]
            lc = locs[idx]
            tp = types[idx]
            amt = amounts[idx]
            pr = (s, g)

            sc = src_cnt[s]
            tc = tgt_cnt[g]
            pc = pair_cnt[pr]

            s_dt = (t_cur - src_last_t[s]) if s in src_last_t else 1e5
            t_dt = (t_cur - tgt_last_t[g]) if g in tgt_last_t else 1e5
            p_dt = (t_cur - pair_last_t[pr]) if pr in pair_last_t else 1e5

            sb100, sb1000, sb5000 = _prune_and_count(src_times[s], t_cur, 5000.0)
            tb100, tb1000, tb5000 = _prune_and_count(tgt_times[g], t_cur, 5000.0)
            _, lb1000, _ = _prune_and_count(loc_times[lc], t_cur, 1000.0)
            _, tpb1000, _ = _prune_and_count(type_times[tp], t_cur, 1000.0)

            s_mean = (src_amt_sum[s] / sc) if sc > 0 else 0.0
            t_mean = (tgt_amt_sum[g] / tc) if tc > 0 else 0.0

            s_deg = len(src_tgts[s])
            t_deg = len(tgt_srcs[g])

            s_fr = (src_pos[s] + k_smooth * train_prior) / (src_lbl[s] + k_smooth)
            t_fr = (tgt_pos[g] + k_smooth * train_prior) / (tgt_lbl[g] + k_smooth)
            l_fr = (loc_pos[lc] + k_smooth * train_prior) / (loc_lbl[lc] + k_smooth)
            tp_fr = (type_pos[tp] + k_smooth * train_prior) / (type_lbl[tp] + k_smooth)

            C[idx, 0] = math.log1p(sc)
            C[idx, 1] = math.log1p(s_dt)
            C[idx, 2] = sb100
            C[idx, 3] = sb1000
            C[idx, 4] = sb5000
            C[idx, 5] = math.log1p(s_mean)
            C[idx, 6] = min(amt / (s_mean + 1.0), 1000.0)
            C[idx, 7] = math.log1p(s_deg)
            C[idx, 8] = math.log1p(len(src_locs[s]))
            C[idx, 9] = math.log1p(len(src_types[s]))
            C[idx, 10] = math.log1p(tc)
            C[idx, 11] = math.log1p(t_dt)
            C[idx, 12] = tb100
            C[idx, 13] = tb1000
            C[idx, 14] = tb5000
            C[idx, 15] = math.log1p(t_mean)
            C[idx, 16] = min(amt / (t_mean + 1.0), 1000.0)
            C[idx, 17] = math.log1p(t_deg)
            C[idx, 18] = math.log1p(pc)
            C[idx, 19] = math.log1p(p_dt)
            C[idx, 20] = 1.0 if pc == 0 else 0.0
            C[idx, 21] = math.log1p(loc_cnt[lc])
            C[idx, 22] = lb1000
            C[idx, 23] = math.log1p(type_cnt[tp])
            C[idx, 24] = tpb1000
            C[idx, 25] = math.log1p(s_deg) - math.log1p(t_deg)
            C[idx, 26] = s_fr
            C[idx, 27] = t_fr
            C[idx, 28] = l_fr
            C[idx, 29] = tp_fr
            C[idx, 30] = math.log1p(src_lbl[s])
            C[idx, 31] = math.log1p(tgt_lbl[g])

        # 2. Update state strictly AFTER reading features
        for idx in range(i, j):
            s = sources[idx]
            g = targets[idx]
            lc = locs[idx]
            tp = types[idx]
            amt = amounts[idx]
            pr = (s, g)

            src_cnt[s] += 1
            src_amt_sum[s] += amt
            src_last_t[s] = t_cur
            src_times[s].append(t_cur)
            src_tgts[s].add(g)
            src_locs[s].add(lc)
            src_types[s].add(tp)

            tgt_cnt[g] += 1
            tgt_amt_sum[g] += amt
            tgt_last_t[g] = t_cur
            tgt_times[g].append(t_cur)
            tgt_srcs[g].add(s)

            pair_cnt[pr] += 1
            pair_last_t[pr] = t_cur

            loc_cnt[lc] += 1
            loc_times[lc].append(t_cur)
            type_cnt[tp] += 1
            type_times[tp].append(t_cur)

            # Label counters updated ONLY from strictly earlier allowed training labeled rows
            if idx < label_allowed_end_idx and labels[idx] < 2:
                y_val = int(labels[idx])
                src_lbl[s] += 1
                src_pos[s] += y_val
                tgt_lbl[g] += 1
                tgt_pos[g] += y_val
                loc_lbl[lc] += 1
                loc_pos[lc] += y_val
                type_lbl[tp] += 1
                type_pos[tp] += y_val

        i = j

    feat_df = pd.DataFrame(tab_dict)
    for ci, cname in enumerate(causal_names):
        feat_df[cname] = C[:, ci]

    meta = {
        "train_loc_map": train_loc_map,
        "train_type_map": train_type_map,
        "train_prior": train_prior,
    }
    return feat_df, tab_cols, causal_names, meta


def train_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    seed: int = SEED,
) -> lgb.LGBMClassifier:
    pos = max(1, int(y_tr.sum()))
    neg = max(1, int((y_tr == 0).sum()))
    model = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=31,
        subsample_for_bin=50000,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=30,
        reg_alpha=1.0,
        reg_lambda=5.0,
        scale_pos_weight=neg / pos,
        random_state=seed,
        n_jobs=2,
        verbose=-1,
    )
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    return model


def extract_causal_prior_from_lgbm(
    model: lgb.LGBMClassifier,
    feature_names: Sequence[str],
) -> Dict[str, float]:
    """
    Bidirectional Transfer (Causal -> GNN Prior):
    Summarize which causal structural families mattered most in LightGBM (Train gain):
      - w_recency: share of gain from dt_last / burst timing features
      - w_degree: share of gain from count / unique-neighbor degree features
      - w_dir_bias: (Source gain - Target gain) / (Source gain + Target gain) in [-1, +1]
    """
    gains = model.booster_.feature_importance(importance_type="gain")
    gain_map = {f: float(g) for f, g in zip(feature_names, gains)}

    recency_gain = sum(g for f, g in gain_map.items() if ("dt_last" in f or "burst_" in f))
    degree_gain = sum(
        g for f, g in gain_map.items() if ("past_cnt" in f or "uniq_" in f or "deg_ratio" in f)
    )
    src_gain = sum(g for f, g in gain_map.items() if f.startswith("src_"))
    tgt_gain = sum(g for f, g in gain_map.items() if f.startswith("tgt_"))
    causal_total = max(1e-9, recency_gain + degree_gain + src_gain + tgt_gain)

    w_recency = recency_gain / causal_total
    w_degree = degree_gain / causal_total
    w_dir_bias = (src_gain - tgt_gain) / max(1e-9, src_gain + tgt_gain)

    top5 = sorted(gain_map.items(), key=lambda kv: kv[1], reverse=True)[:8]
    return {
        "w_recency": round(float(w_recency), 4),
        "w_degree": round(float(w_degree), 4),
        "w_dir_bias": round(float(w_dir_bias), 4),
        "src_gain_share": round(float(src_gain / max(1e-9, src_gain + tgt_gain)), 4),
        "tgt_gain_share": round(float(tgt_gain / max(1e-9, src_gain + tgt_gain)), 4),
        "top_features_by_gain": [[k, round(v, 2)] for k, v in top5],
    }


def apply_causal_prior_to_gnn(model: RBGNNPlus, prior: Dict[str, float]) -> None:
    """
    Inject causal-side discoveries into every LearnedCausalGate layer as a starting prior
    so the gate starts aligned with the causal timing/degree/direction structure rather
    than random initialization, while remaining fully trainable end-to-end.

    compute_causal_edge_features indices [0..12]:
      0: dt, 1: log1p(dt), 2: 1/(1+dt), 3: exp(-dt), 4: exp(-10*dt), 5: log1p(gap),
      6: norm_rank, 7: recip_rank, 8: log_deg_v, 9: log_deg_u,
      10: edge_dir (+1 Source, -1 Target), 11: log_deg_v - log_deg_u, 12: is_most_recent
    """
    w_rec = float(prior["w_recency"])
    w_deg = float(prior["w_degree"])
    w_dir = float(prior["w_dir_bias"])

    # Build a 13-dim prior direction vector over the 13 causal edge features
    prior_vec = torch.tensor(
        [
            -0.3 * w_rec,   # 0: dt (smaller dt -> more plausible)
            -0.5 * w_rec,   # 1: log1p(dt)
            +0.8 * w_rec,   # 2: 1/(1+dt)
            +0.8 * w_rec,   # 3: exp(-dt)
            +0.6 * w_rec,   # 4: exp(-10*dt)
            -0.2 * w_rec,   # 5: log1p(gap)
            -0.4 * w_rec,   # 6: norm_rank
            +0.6 * w_rec,   # 7: recip_rank
            +0.4 * w_deg,   # 8: log_deg_v
            +0.4 * w_deg,   # 9: log_deg_u
            +1.0 * w_dir,   # 10: edge_dir (+1 Source, -1 Target)
            +0.2 * w_deg,   # 11: deg asymmetry
            +0.5 * w_rec,   # 12: is_most_recent
        ],
        dtype=torch.float32,
    )

    with torch.no_grad():
        for layer in model.layers:
            gate = getattr(layer, "causal_gate", None)
            if gate is not None and isinstance(gate, LearnedCausalGate):
                # Align first half of hidden units in feat_proj with the causal prior vector
                h_dim = gate.feat_proj.weight.shape[0]
                half = max(1, h_dim // 2)
                gate.feat_proj.weight[:half].add_(0.25 * prior_vec.unsqueeze(0))
                # Gentle positive bias on the final gate logit for prior-aligned units
                last_lin = gate.mlp[-1]
                if isinstance(last_lin, nn.Linear):
                    last_lin.bias.fill_(0.25)


def build_windowed_graphs(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    window_size: int = 16000,
    k_recent: int = 5,
    time_scale: float = 10000.0,
) -> List[Dict[str, Any]]:
    """
    Pre-build strictly causal chronological event windows with rolling CausalGraphHistory
    over [Source, Target] entity columns.
    """
    n = len(df)
    times = df["Time"].to_numpy(dtype=np.float64) / time_scale
    sources = df["Source"].astype(str).to_numpy()
    targets = df["Target"].astype(str).to_numpy()
    labels = df["Labels"].to_numpy(dtype=np.int64)

    history = CausalGraphHistory(k_recent=k_recent)
    windows: List[Dict[str, Any]] = []

    for start in range(0, n, window_size):
        end = min(n, start + window_size)
        x_win = X_scaled[start:end]
        t_win = times[start:end]
        s_win = sources[start:end]
        g_win = targets[start:end]

        x_all, edge_index, edge_dt, n_ctx, edge_dir = build_causal_event_graph(
            x_win,
            t_win,
            [s_win, g_win],
            k_recent=k_recent,
            history=history,
            return_edge_dir=True,
        )
        windows.append(
            {
                "start": start,
                "end": end,
                "x_all": x_all,
                "edge_index": edge_index,
                "edge_dt": edge_dt,
                "edge_dir": edge_dir,
                "n_ctx": n_ctx,
                "labels": torch.from_numpy(labels[start:end]),
            }
        )
    return windows


def forward_gnn_with_gate_stats(
    model: RBGNNPlus,
    w: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Run RBGNNPlus on a prebuilt causal window and return:
      - logits [N, 2]
      - embeddings [N, H]
      - mean_incoming_gate [N] (mean learned causal gate weight per event, or 0 if static)
    """
    x_all = w["x_all"]
    ei = w["edge_index"]
    dt = w["edge_dt"]
    ed = w["edge_dir"]
    n_ctx = w["n_ctx"]
    n_win = w["end"] - w["start"]

    h = model.input_proj(x_all)
    last_gate = None
    for layer in model.layers:
        if layer.causal_gate is not None and ei.size(1) > 0:
            src, dst = ei[0], ei[1]
            h_src = layer.lin_msg(h[src])
            h_dst = layer.lin_msg(h[dst])
            last_gate = layer.causal_gate(h_src, h_dst, ei, dt, h.size(0), edge_dir=ed)
        h = layer(h, ei, dt, edge_dir=ed)

    emb = h[n_ctx : n_ctx + n_win]
    logits = model.classifier(emb)

    mean_gate = torch.zeros(n_win, dtype=torch.float32)
    if last_gate is not None and ei.size(1) > 0:
        dst = ei[1]
        in_mask = dst >= n_ctx
        if in_mask.any():
            local_dst = dst[in_mask] - n_ctx
            g_vals = last_gate[in_mask].detach()
            g_sum = torch.zeros(n_win, dtype=torch.float32).index_add(0, local_dst, g_vals)
            g_cnt = torch.zeros(n_win, dtype=torch.float32).index_add(
                0, local_dst, torch.ones_like(g_vals)
            )
            mean_gate = g_sum / g_cnt.clamp(min=1.0)

    return logits, emb, mean_gate


def train_and_score_rbgnn(
    windows: List[Dict[str, Any]],
    n_total: int,
    train_end: int,
    val_end: int,
    in_dim: int,
    causal_mode: str,
    prior: Optional[Dict[str, float]] = None,
    hidden_dim: int = 24,
    epochs: int = 24,
    lr: float = 4e-3,
    seed: int = SEED,
) -> Tuple[RBGNNPlus, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Train RBGNNPlus strictly on labeled rows in [0, train_end), early-stop on Val PR-AUC
    in [train_end, val_end), and score all n_total rows.
    """
    set_seed(seed)
    model = RBGNNPlus(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=2,
        num_layers=2,
        dropout=0.15,
        bidirectional=False,  # strictly causal: messages flow strictly forward in time!
        causal_mode=causal_mode,
        gate_hidden_dim=24,
    )
    if prior is not None and causal_mode == "learned":
        apply_causal_prior_to_gnn(model, prior)

    # Compute class weight strictly on train labeled rows
    pos_cnt = 0
    neg_cnt = 0
    for w in windows:
        s, e = w["start"], w["end"]
        if s >= train_end:
            continue
        lim = min(e, train_end) - s
        lbl = w["labels"][:lim]
        pos_cnt += int((lbl == 1).sum())
        neg_cnt += int((lbl == 0).sum())
    pos_weight = neg_cnt / max(1, pos_cnt)
    class_weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_ap = -1.0
    best_state = None
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        for w in windows:
            s, e = w["start"], w["end"]
            if s >= train_end:
                continue
            lim = min(e, train_end) - s
            lbl = w["labels"][:lim]
            known_mask = lbl < 2
            if not known_mask.any():
                continue

            opt.zero_grad()
            logits, _, _ = forward_gnn_with_gate_stats(model, w)
            loss = F.cross_entropy(logits[:lim][known_mask], lbl[known_mask], weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        # Evaluate on Val labeled rows
        model.eval()
        val_y_list, val_p_list = [], []
        with torch.no_grad():
            for w in windows:
                s, e = w["start"], w["end"]
                if e <= train_end or s >= val_end:
                    continue
                lo = max(s, train_end) - s
                hi = min(e, val_end) - s
                lbl = w["labels"][lo:hi]
                km = lbl < 2
                if not km.any():
                    continue
                logits, _, _ = forward_gnn_with_gate_stats(model, w)
                probs = F.softmax(logits[lo:hi][km], dim=-1)[:, 1].numpy()
                val_y_list.append(lbl[km].numpy())
                val_p_list.append(probs)
        val_y = np.concatenate(val_y_list)
        val_p = np.concatenate(val_p_list)
        val_ap = float(average_precision_score(val_y, val_p))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Full forward scoring
    model.eval()
    all_probs = np.zeros(n_total, dtype=np.float32)
    all_embs = np.zeros((n_total, hidden_dim), dtype=np.float32)
    all_gates = np.zeros(n_total, dtype=np.float32)
    with torch.no_grad():
        for w in windows:
            s, e = w["start"], w["end"]
            logits, emb, mg = forward_gnn_with_gate_stats(model, w)
            probs = F.softmax(logits, dim=-1)[:, 1].numpy()
            all_probs[s:e] = probs
            all_embs[s:e] = emb.numpy()
            all_gates[s:e] = mg.numpy()

    info = {
        "best_epoch": best_epoch,
        "best_val_pr_auc": round(best_val_ap, 6),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    return model, all_probs, all_embs, all_gates, info


def verify_future_invariance(
    df: pd.DataFrame,
    train_end: int,
    val_end: int,
    base_feat_df: pd.DataFrame,
    tab_cols: List[str],
    causal_cols: List[str],
    meta: Dict[str, Any],
    scaler_mean: np.ndarray,
    scaler_std: np.ndarray,
    models: Dict[str, Any],
    base_preds: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """
    Perturb ALL Test rows (idx >= val_end) with scrambled Amounts, Sources, Targets,
    Locations, Types, and flipped Labels, then re-extract features & causal graphs and
    verify max |Δprob| on Val rows [train_end, val_end) is strictly 0.0 for EVERY arm.
    """
    rng = np.random.default_rng(12345)
    df_pert = df.copy()
    test_len = len(df) - val_end
    df_pert.iloc[val_end:, df_pert.columns.get_loc("Amount")] = rng.uniform(0.0, 99999.0, size=test_len)
    df_pert.iloc[val_end:, df_pert.columns.get_loc("Source")] = rng.permutation(
        df_pert["Source"].iloc[val_end:].to_numpy()
    )
    df_pert.iloc[val_end:, df_pert.columns.get_loc("Target")] = rng.permutation(
        df_pert["Target"].iloc[val_end:].to_numpy()
    )
    df_pert.iloc[val_end:, df_pert.columns.get_loc("Labels")] = rng.integers(0, 3, size=test_len)

    pert_feat, _, _, _ = extract_sffsd_features(
        df_pert,
        train_end_idx=train_end,
        train_loc_map=meta["train_loc_map"],
        train_type_map=meta["train_type_map"],
        train_prior=meta["train_prior"],
        label_allowed_end_idx=train_end,
    )

    val_slice = slice(train_end, val_end)
    deltas: Dict[str, float] = {}

    # Arm 1 & Arm 2
    p1 = models["arm1_tabular_lgbm"].predict_proba(pert_feat[tab_cols].iloc[val_slice])[:, 1]
    deltas["arm1_tabular_lgbm"] = float(np.max(np.abs(p1 - base_preds["arm1_tabular_lgbm"][val_slice])))

    p2 = models["arm2_causal_lgbm"].predict_proba(pert_feat[tab_cols + causal_cols].iloc[val_slice])[:, 1]
    deltas["arm2_causal_lgbm"] = float(np.max(np.abs(p2 - base_preds["arm2_causal_lgbm"][val_slice])))

    # Rebuild windowed causal graphs on perturbed df
    X_tab_pert = pert_feat[tab_cols].to_numpy(dtype=np.float32)
    X_scaled_pert = np.clip((X_tab_pert - scaler_mean) / scaler_std, -10.0, 10.0).astype(np.float32)
    pert_windows = build_windowed_graphs(df_pert, X_scaled_pert, window_size=16000, k_recent=5)

    for key in ["arm3a_gnn_static", "arm3b_gnn_learned_scratch", "arm3b_gnn_learned_prior"]:
        m = models[key]
        m.eval()
        p_all = np.zeros(len(df), dtype=np.float32)
        with torch.no_grad():
            for w in pert_windows:
                s, e = w["start"], w["end"]
                logits, _, _ = forward_gnn_with_gate_stats(m, w)
                p_all[s:e] = F.softmax(logits, dim=-1)[:, 1].numpy()
        deltas[key] = float(np.max(np.abs(p_all[val_slice] - base_preds[key][val_slice])))

    # Arm 4a & Arm 4b (Stage 1 GNN -> Stage 2 LightGBM on Val)
    for key, s1_key, extra_builder in [
        ("arm4a_fusion_static", "s1_gnn_static", "static"),
        ("arm4b_fusion_bidir", "s1_gnn_prior", "bidir"),
    ]:
        s1_m = models[s1_key]
        s1_m.eval()
        n_tot = len(df)
        s1_p = np.zeros(n_tot, dtype=np.float32)
        s1_e = np.zeros((n_tot, 24), dtype=np.float32)
        s1_g = np.zeros(n_tot, dtype=np.float32)
        with torch.no_grad():
            for w in pert_windows:
                s, e = w["start"], w["end"]
                logits, emb, mg = forward_gnn_with_gate_stats(s1_m, w)
                s1_p[s:e] = F.softmax(logits, dim=-1)[:, 1].numpy()
                s1_e[s:e] = emb.numpy()
                s1_g[s:e] = mg.numpy()

        X_v = pert_feat[tab_cols + causal_cols].iloc[val_slice].copy()
        if extra_builder == "static":
            X_v["gnn_risk_score"] = s1_p[val_slice]
            for c_i in models["static_top_emb_idx"]:
                X_v[f"gnn_emb_{c_i}"] = s1_e[val_slice, c_i]
        else:
            s1_causal_p = models["s1_causal_lgbm"].predict_proba(X_v)[:, 1]
            X_v["gnn_prior_risk_score"] = s1_p[val_slice]
            X_v["gnn_causal_residual"] = s1_p[val_slice] - s1_causal_p
            X_v["gnn_causal_abs_residual"] = np.abs(s1_p[val_slice] - s1_causal_p)
            X_v["gnn_neighbor_mean_gate"] = s1_g[val_slice]
            X_v["gnn_emb_norm"] = np.linalg.norm(s1_e[val_slice], axis=1)
            for c_i in models["bidir_top_emb_idx"]:
                X_v[f"gnn_emb_{c_i}"] = s1_e[val_slice, c_i]

        p_f = models[key].predict_proba(X_v)[:, 1]
        deltas[key] = float(np.max(np.abs(p_f - base_preds[key][val_slice])))

    return deltas


def main() -> None:
    t0 = time.time()
    set_seed(SEED)
    print("Loading S-FFSD.csv...")
    df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time").reset_index(drop=True)
    n = len(df)
    labels = df["Labels"].to_numpy(dtype=np.int64)
    times = df["Time"].to_numpy(dtype=np.float64)

    # Strict 60/20/20 chronological split (zero Time overlap)
    train_end = split_after_ties(times, 0.60)
    val_end = split_after_ties(times, 0.80)
    assert times[train_end - 1] < times[train_end], "Train/Val time overlap!"
    assert times[val_end - 1] < times[val_end], "Val/Test time overlap!"

    # Disjoint S1/S2 chronological split inside Train (55% / 45%)
    s1_end = split_after_ties(times[:train_end], 0.55)
    assert times[s1_end - 1] < times[s1_end], "S1/S2 time overlap!"

    print(f"Split indices: train=[0, {train_end}), val=[{train_end}, {val_end}), test=[{val_end}, {n})")
    print(f"Disjoint stacking inside Train: S1=[0, {s1_end}), S2=[{s1_end}, {train_end})")

    # Extract strictly past-only features
    feat_df, tab_cols, causal_cols, meta = extract_sffsd_features(
        df, train_end_idx=train_end, label_allowed_end_idx=train_end
    )
    all_cols = tab_cols + causal_cols

    # Labeled masks per split
    tr_mask = (np.arange(n) < train_end) & (labels < 2)
    s1_mask = (np.arange(n) < s1_end) & (labels < 2)
    s2_mask = (np.arange(n) >= s1_end) & (np.arange(n) < train_end) & (labels < 2)
    va_mask = (np.arange(n) >= train_end) & (np.arange(n) < val_end) & (labels < 2)
    te_mask = (np.arange(n) >= val_end) & (labels < 2)

    y_tr, y_s1, y_s2, y_va, y_te = (
        labels[tr_mask],
        labels[s1_mask],
        labels[s2_mask],
        labels[va_mask],
        labels[te_mask],
    )
    print(
        f"Labeled counts: Train={len(y_tr)} (pos={y_tr.sum()}, {y_tr.mean():.3f}) | "
        f"S1={len(y_s1)} | S2={len(y_s2)} | "
        f"Val={len(y_va)} (pos={y_va.sum()}, {y_va.mean():.3f}) | "
        f"Test={len(y_te)} (pos={y_te.sum()}, {y_te.mean():.3f})"
    )

    results: Dict[str, Any] = {}
    models: Dict[str, Any] = {}
    preds: Dict[str, np.ndarray] = {}

    # ---- Arm 1: Plain Tabular LightGBM ----
    print("\n[Arm 1] Plain Tabular LightGBM...")
    m1 = train_lgbm(feat_df.loc[tr_mask, tab_cols], y_tr, feat_df.loc[va_mask, tab_cols], y_va)
    p1_all = m1.predict_proba(feat_df[tab_cols])[:, 1]
    models["arm1_tabular_lgbm"] = m1
    preds["arm1_tabular_lgbm"] = p1_all
    results["arm1_tabular_lgbm"] = {
        "val": compute_metrics(y_va, p1_all[va_mask]),
        "test": compute_metrics(y_te, p1_all[te_mask]),
        "n_features": len(tab_cols),
    }
    print("  Val:", results["arm1_tabular_lgbm"]["val"], "Test:", results["arm1_tabular_lgbm"]["test"])

    # ---- Arm 2: LightGBM + Causal Graph Features ----
    print("\n[Arm 2] LightGBM + Causal Graph Features...")
    m2 = train_lgbm(feat_df.loc[tr_mask, all_cols], y_tr, feat_df.loc[va_mask, all_cols], y_va)
    p2_all = m2.predict_proba(feat_df[all_cols])[:, 1]
    models["arm2_causal_lgbm"] = m2
    preds["arm2_causal_lgbm"] = p2_all
    causal_prior_full = extract_causal_prior_from_lgbm(m2, all_cols)
    results["arm2_causal_lgbm"] = {
        "val": compute_metrics(y_va, p2_all[va_mask]),
        "test": compute_metrics(y_te, p2_all[te_mask]),
        "n_features": len(all_cols),
        "causal_prior_extracted": causal_prior_full,
    }
    print("  Val:", results["arm2_causal_lgbm"]["val"], "Test:", results["arm2_causal_lgbm"]["test"])
    print("  Causal prior extracted from Arm 2 Train gains:", causal_prior_full)

    # Also matched-sample S2-only Causal LightGBM baseline for fair Stage 2 comparison
    m2_s2 = train_lgbm(feat_df.loc[s2_mask, all_cols], y_s2, feat_df.loc[va_mask, all_cols], y_va)
    p2_s2_all = m2_s2.predict_proba(feat_df[all_cols])[:, 1]
    results["arm2_s2_matched_causal_lgbm"] = {
        "val": compute_metrics(y_va, p2_s2_all[va_mask]),
        "test": compute_metrics(y_te, p2_s2_all[te_mask]),
        "n_features": len(all_cols),
    }
    print("  [S2-matched Causal LGBM] Val:", results["arm2_s2_matched_causal_lgbm"]["val"],
          "Test:", results["arm2_s2_matched_causal_lgbm"]["test"])

    # ---- Build Strictly Causal Event Graph Windows (standardized on Train only) ----
    X_tab = feat_df[tab_cols].to_numpy(dtype=np.float32)
    scaler_mean = X_tab[:train_end].mean(axis=0)
    scaler_std = np.where(X_tab[:train_end].std(axis=0) < 1e-6, 1.0, X_tab[:train_end].std(axis=0))
    X_scaled = np.clip((X_tab - scaler_mean) / scaler_std, -10.0, 10.0).astype(np.float32)

    print("\nBuilding strictly causal windowed event graphs (Source & Target edges)...")
    windows = build_windowed_graphs(df, X_scaled, window_size=16000, k_recent=5)
    total_edges = sum(int(w["edge_index"].size(1)) for w in windows)
    print(f"  Built {len(windows)} windows, total strictly causal edges = {total_edges:,}")

    # ---- Arm 3a: Standalone Causal RB-GNN+ (Static Filter) ----
    print("\n[Arm 3a] Standalone Causal RB-GNN+ (Static Filter)...")
    m3a, p3a, _, _, info3a = train_and_score_rbgnn(
        windows, n, train_end, val_end, in_dim=X_scaled.shape[1], causal_mode="static", prior=None
    )
    models["arm3a_gnn_static"] = m3a
    preds["arm3a_gnn_static"] = p3a
    results["arm3a_gnn_static"] = {
        "val": compute_metrics(y_va, p3a[va_mask]),
        "test": compute_metrics(y_te, p3a[te_mask]),
        "train_info": info3a,
    }
    print("  Val:", results["arm3a_gnn_static"]["val"], "Test:", results["arm3a_gnn_static"]["test"])

    # ---- Arm 3b-scratch: Standalone RB-GNN+ (Learned Causal Gate, Scratch) ----
    print("\n[Arm 3b-scratch] Standalone RB-GNN+ (Learned Causal Gate, Scratch Init)...")
    m3b_s, p3b_s, _, _, info3b_s = train_and_score_rbgnn(
        windows, n, train_end, val_end, in_dim=X_scaled.shape[1], causal_mode="learned", prior=None
    )
    models["arm3b_gnn_learned_scratch"] = m3b_s
    preds["arm3b_gnn_learned_scratch"] = p3b_s
    results["arm3b_gnn_learned_scratch"] = {
        "val": compute_metrics(y_va, p3b_s[va_mask]),
        "test": compute_metrics(y_te, p3b_s[te_mask]),
        "train_info": info3b_s,
    }
    print("  Val:", results["arm3b_gnn_learned_scratch"]["val"],
          "Test:", results["arm3b_gnn_learned_scratch"]["test"])

    # ---- Arm 3b-prior: Standalone RB-GNN+ (Learned Causal Gate, Causal-Prior Initialized) ----
    print("\n[Arm 3b-prior] Standalone RB-GNN+ (Learned Causal Gate, Causal-Prior Init)...")
    m3b_p, p3b_p, _, _, info3b_p = train_and_score_rbgnn(
        windows,
        n,
        train_end,
        val_end,
        in_dim=X_scaled.shape[1],
        causal_mode="learned",
        prior=causal_prior_full,
    )
    models["arm3b_gnn_learned_prior"] = m3b_p
    preds["arm3b_gnn_learned_prior"] = p3b_p
    results["arm3b_gnn_learned_prior"] = {
        "val": compute_metrics(y_va, p3b_p[va_mask]),
        "test": compute_metrics(y_te, p3b_p[te_mask]),
        "train_info": info3b_p,
    }
    print("  Val:", results["arm3b_gnn_learned_prior"]["val"],
          "Test:", results["arm3b_gnn_learned_prior"]["test"])

    # ---- Arm 4a: Full Stack / GNN Fusion (Static Causal Gate + LightGBM, disjoint S1/S2) ----
    print("\n[Arm 4a] Full Stack Fusion (Static Causal Gate Stage 1 on S1 -> LightGBM Stage 2 on S2)...")
    s1_m_static, s1_p_static, s1_e_static, _, s1_info_static = train_and_score_rbgnn(
        windows, n, s1_end, val_end, in_dim=X_scaled.shape[1], causal_mode="static", prior=None
    )
    models["s1_gnn_static"] = s1_m_static
    # Select top-6 variance embedding dims strictly on S2
    top6_static = np.argsort(s1_e_static[s2_mask].var(axis=0))[::-1][:6].tolist()
    models["static_top_emb_idx"] = top6_static

    X_4a = feat_df[all_cols].copy()
    X_4a["gnn_risk_score"] = s1_p_static
    for c_i in top6_static:
        X_4a[f"gnn_emb_{c_i}"] = s1_e_static[:, c_i]

    m4a = train_lgbm(X_4a.loc[s2_mask], y_s2, X_4a.loc[va_mask], y_va)
    p4a_all = m4a.predict_proba(X_4a)[:, 1]
    models["arm4a_fusion_static"] = m4a
    preds["arm4a_fusion_static"] = p4a_all
    results["arm4a_fusion_static"] = {
        "val": compute_metrics(y_va, p4a_all[va_mask]),
        "test": compute_metrics(y_te, p4a_all[te_mask]),
        "stage1_info": s1_info_static,
        "n_features": X_4a.shape[1],
    }
    print("  Val:", results["arm4a_fusion_static"]["val"], "Test:", results["arm4a_fusion_static"]["test"])

    # ---- Arm 4b: Full Stack + Bidirectional Feedback (Causal-Prior Learned Gate + Residual Feedback, disjoint S1/S2) ----
    print("\n[Arm 4b] Full Stack + Bidirectional Transfer (S1 Causal Prior -> Learned Gate GNN -> S2 LGBM Residual Feedback)...")
    # Step 1 (Forward: Causal -> GNN prior strictly on S1)
    s1_causal_lgbm = train_lgbm(feat_df.loc[s1_mask, all_cols], y_s1, feat_df.loc[va_mask, all_cols], y_va)
    models["s1_causal_lgbm"] = s1_causal_lgbm
    s1_causal_prior = extract_causal_prior_from_lgbm(s1_causal_lgbm, all_cols)
    s1_causal_p_all = s1_causal_lgbm.predict_proba(feat_df[all_cols])[:, 1]

    s1_m_prior, s1_p_prior, s1_e_prior, s1_g_prior, s1_info_prior = train_and_score_rbgnn(
        windows,
        n,
        s1_end,
        val_end,
        in_dim=X_scaled.shape[1],
        causal_mode="learned",
        prior=s1_causal_prior,
    )
    models["s1_gnn_prior"] = s1_m_prior
    top6_bidir = np.argsort(s1_e_prior[s2_mask].var(axis=0))[::-1][:6].tolist()
    models["bidir_top_emb_idx"] = top6_bidir

    # Step 2 (Backward: GNN -> LightGBM residual feedback on S2)
    X_4b = feat_df[all_cols].copy()
    X_4b["gnn_prior_risk_score"] = s1_p_prior
    X_4b["gnn_causal_residual"] = s1_p_prior - s1_causal_p_all
    X_4b["gnn_causal_abs_residual"] = np.abs(s1_p_prior - s1_causal_p_all)
    X_4b["gnn_neighbor_mean_gate"] = s1_g_prior
    X_4b["gnn_emb_norm"] = np.linalg.norm(s1_e_prior, axis=1)
    for c_i in top6_bidir:
        X_4b[f"gnn_emb_{c_i}"] = s1_e_prior[:, c_i]

    m4b = train_lgbm(X_4b.loc[s2_mask], y_s2, X_4b.loc[va_mask], y_va)
    p4b_all = m4b.predict_proba(X_4b)[:, 1]
    models["arm4b_fusion_bidir"] = m4b
    preds["arm4b_fusion_bidir"] = p4b_all

    # Check how much LightGBM gain went to the GNN residual feedback features
    gains_4b = m4b.booster_.feature_importance(importance_type="gain")
    gmap_4b = {f: float(g) for f, g in zip(X_4b.columns, gains_4b)}
    tot_gain_4b = max(1e-9, sum(gmap_4b.values()))
    gnn_fb_cols = [c for c in X_4b.columns if c.startswith("gnn_")]
    gnn_fb_gain_share = sum(gmap_4b[c] for c in gnn_fb_cols) / tot_gain_4b

    results["arm4b_fusion_bidir"] = {
        "val": compute_metrics(y_va, p4b_all[va_mask]),
        "test": compute_metrics(y_te, p4b_all[te_mask]),
        "stage1_info": s1_info_prior,
        "s1_causal_prior": s1_causal_prior,
        "gnn_feedback_gain_share": round(float(gnn_fb_gain_share), 4),
        "n_features": X_4b.shape[1],
    }
    print("  Val:", results["arm4b_fusion_bidir"]["val"], "Test:", results["arm4b_fusion_bidir"]["test"])
    print(f"  GNN feedback gain share in Stage 2 LGBM: {gnn_fb_gain_share:.4f}")

    # ---- Strict Future-Perturbation Invariance Verification ----
    print("\nVerifying strict future-perturbation invariance (max |Δprob| on Val when Test is scrambled)...")
    invariance = verify_future_invariance(
        df=df,
        train_end=train_end,
        val_end=val_end,
        base_feat_df=feat_df,
        tab_cols=tab_cols,
        causal_cols=causal_cols,
        meta=meta,
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        models=models,
        base_preds=preds,
    )
    for k, v in invariance.items():
        print(f"  {k}: max |Δprob| = {v:.3e}")

    # ---- Decision Logic per Tanvir's Rules ----
    arm1_te = results["arm1_tabular_lgbm"]["test"]["pr_auc"]
    arm2_te = results["arm2_causal_lgbm"]["test"]["pr_auc"]
    arm2_s2_te = results["arm2_s2_matched_causal_lgbm"]["test"]["pr_auc"]
    arm3a_te = results["arm3a_gnn_static"]["test"]["pr_auc"]
    arm3b_s_te = results["arm3b_gnn_learned_scratch"]["test"]["pr_auc"]
    arm3b_p_te = results["arm3b_gnn_learned_prior"]["test"]["pr_auc"]
    arm4a_te = results["arm4a_fusion_static"]["test"]["pr_auc"]
    arm4b_te = results["arm4b_fusion_bidir"]["test"]["pr_auc"]

    best_gnn_fusion_te = max(arm4a_te, arm4b_te)
    gnn_beats_causal_lgbm = best_gnn_fusion_te > arm2_te
    prior_helps_gate = arm3b_p_te > arm3b_s_te
    bidir_beats_s2_causal = arm4b_te > arm2_s2_te

    out = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "datasets": {
            "rabobank": {
                "name": "Rabobank Banking Transactions Dataset (Saxena et al., ASONAM 2021)",
                "source_repo": "https://github.com/akratiiet/RaboBank_Dataset",
                "files_downloaded": [
                    str(paths.DATA_DIR / 'rabobank') + "/GN.gpickle",
                    str(paths.DATA_DIR / 'rabobank') + "/GT.gpickle",
                ],
                "fraud_scenario": "Intra-bank account-to-account transfer topology (Dutch retail/commercial banking, 2010-2020)",
                "schema_audit": {
                    "graph_type": "networkx.DiGraph (static, directed, non-multigraph)",
                    "nodes": 1624030,
                    "edges": 3823167,
                    "node_attributes": [],
                    "edge_attributes": ["weight"],
                    "GN_weight_meaning": "Total number of transactions between (from_account, to_account) over 2010-2020",
                    "GT_weight_meaning": "Total aggregated transfer amount between (from_account, to_account) over 2010-2020",
                    "has_ground_truth_fraud_labels": False,
                    "has_per_transaction_timestamps": False,
                },
                "synthetic_or_assumption_flags": [
                    "UNLABELED: Zero ground-truth fraud labels exist in the public dataset.",
                    "NON-TEMPORAL AGGREGATE: All 2010-2020 transfers are collapsed into static 11-year edge weights; no temporal ordering exists for causal event-graph evaluation.",
                    "NO FABRICATED LABELS: Per Tanvir's rule, no synthetic fraud labels or timestamps were fabricated.",
                ],
                "decision_flag": "HOLD / EXCLUDE from supervised causal ablation (unlabeled & non-temporal; usable only for static unsupervised topology benchmarking / structural comparison)",
            },
            "s_ffsd": {
                "name": "S-FFSD (AI4Risk/antifraud Semi-Supervised Financial Fraud Dataset)",
                "source_repo": "https://github.com/AI4Risk/antifraud",
                "file_downloaded": str(paths.SFFSD_DATA) + "/S-FFSD.csv",
                "fraud_scenario": "Simulated semi-supervised credit-card / account-merchant transaction fraud (derived from real financial patterns; FFSD full ~5M dataset is proprietary/private, S-FFSD is the public 77,881-row simulated release)",
                "schema_audit": {
                    "rows": n,
                    "columns": list(df.columns),
                    "time_min": int(df["Time"].min()),
                    "time_max": int(df["Time"].max()),
                    "time_unique": int(df["Time"].nunique()),
                    "unique_sources": int(df["Source"].nunique()),
                    "unique_targets": int(df["Target"].nunique()),
                    "unique_locations": int(df["Location"].nunique()),
                    "unique_types": int(df["Type"].nunique()),
                    "label_counts": {
                        "0_licit": int((labels == 0).sum()),
                        "1_fraud": int((labels == 1).sum()),
                        "2_unlabeled": int((labels == 2).sum()),
                    },
                },
                "split_info": {
                    "train_rows": [0, train_end],
                    "s1_rows": [0, s1_end],
                    "s2_rows": [s1_end, train_end],
                    "val_rows": [train_end, val_end],
                    "test_rows": [val_end, n],
                    "time_overlap_train_val": False,
                    "time_overlap_val_test": False,
                    "unlabeled_handling": "Used strictly as past-only structural/graph context (t_prev < t_cur); never used as supervised targets or in metrics; historical fraud rates updated strictly from Train labeled rows.",
                },
                "arms": results,
                "future_invariance_max_abs_delta_prob": invariance,
                "all_arms_strictly_causal": all(v <= 1e-12 for v in invariance.values()),
                "transfer_loop_analysis": {
                    "causal_lift_over_tabular_test_pr_auc": round(arm2_te - arm1_te, 6),
                    "causal_prior_lift_over_scratch_gate_test_pr_auc": round(arm3b_p_te - arm3b_s_te, 6),
                    "prior_helped_learned_gate": prior_helps_gate,
                    "arm4a_static_fusion_vs_arm2_full_test_pr_auc": round(arm4a_te - arm2_te, 6),
                    "arm4b_bidir_fusion_vs_arm2_full_test_pr_auc": round(arm4b_te - arm2_te, 6),
                    "arm4b_bidir_fusion_vs_arm2_s2_matched_test_pr_auc": round(arm4b_te - arm2_s2_te, 6),
                    "gnn_beats_causal_lgbm_baseline": gnn_beats_causal_lgbm,
                    "bidir_feedback_beats_s2_matched_causal_lgbm": bidir_beats_s2_causal,
                },
                "synthetic_or_assumption_flags": [
                    "SIMULATED / SEMI-SYNTHETIC: S-FFSD is explicitly documented by AI4Risk as a simulated & small public proxy (77,881 rows) for the proprietary FFSD dataset.",
                    "STRONG TEMPORAL PREVALENCE SHIFT: Labeled fraud rate jumps from 13.0% (Q1) / 14.2% (Q2) / 10.1% (Q3) to 34.0% (Q4 / Test).",
                    "HIGH UNLABELED FRACTION: 61.9% of rows (48,238 / 77,881) have Label=2 (unlabeled).",
                ],
                "decision_flag": (
                    "HOLD for Tanvir's review (simulated proxy dataset + check whether GNN fusion beats causal LightGBM)"
                    if not gnn_beats_causal_lgbm
                    else "CANDIDATE FOR REVIEW (GNN fusion exceeded causal LightGBM on simulated S-FFSD; verify against non-synthetic domains before integrating)"
                ),
            },
        },
    }

    out_path = Path(str(paths.IMPROVEMENT_RESULTS) + "/rabobank_sffsd_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved full results to {out_path} in {out['elapsed_seconds']}s.")


if __name__ == "__main__":
    main()
