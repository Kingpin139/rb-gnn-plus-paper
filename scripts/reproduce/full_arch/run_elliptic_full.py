#!/usr/bin/env python3
"""RG-83 Dataset 2: Elliptic++ full RB-GNN+ architecture check (5 seeds: 42-46).

Protocol matches <workspace>/rg80-scorecard/run_elliptic.py EXACTLY:
  - Train: steps 1..29 (26,381 labeled, 2,871 illicit)
  - Val:   steps 30..34 (3,513 labeled, 591 illicit)
  - Test:  steps 35..49 (16,670 labeled, 1,083 illicit)
  - 5 seeds: 42, 43, 44, 45, 46
  - Reuses rg80 bank_scorer.py, CalmGuardConfig, and repo LongRangeResidualStage.

Entity-structure validity for Elliptic++ (one-time Bitcoin transaction nodes):
  - Group A (Account Periodicity / Rhythm): NOT structurally valid (each node is a
    one-time Bitcoin transaction, not a recurring account). Omitted.
  - Group B (Delayed Cause-and-Effect): VALID via causal incoming transaction edges
    (temporal lag distribution, dormancy wakeup >=5 steps, delayed 1-hop confirmed-illicit
    exposure with label_delay=2 steps, strictly train labels <=29).
  - Group C (Long-Range 2-3 Hop Graph Links): VALID via causal transaction DAG
    (2-hop and 3-hop ancestor reach, relation-type breakdown, delayed confirmed-illicit
    exposure with label_delay=2 steps).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

THREADS = int(os.environ.get("TORCH_NUM_THREADS", "8"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

REPO_SRC = str(paths.SRC_DIR)
sys.path.insert(0, REPO_SRC)
sys.path.insert(0, str(paths.SCORECARD_DIR))

import bank_scorer as BS  # noqa: E402
from hybrid_fraud.models.calm_guard import TemporalGRUGNN  # noqa: E402
from hybrid_fraud.models.long_range import LongRangeConfig, LongRangeResidualStage  # noqa: E402

torch.set_num_threads(THREADS)

OUT = Path(str(paths.FULL_ARCH_DIR))
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(str(paths.OUTPUT_DIR / 'elliptic_residual') + "/elliptic_cache.npz")
RG80_JSON = Path(str(paths.SCORECARD_OUT) + "/elliptic_scorecard.json")
SEEDS = [42, 43, 44, 45, 46]
EPOCHS = 35
LR = 3e-3
LABEL_DELAY = 2
TRAIN_MAX_STEP = 29


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def tune_fusion_weight(p_base_va: np.ndarray, p_gnn_va: np.ndarray, y_va: np.ndarray) -> float:
    zl = _logit(p_base_va)
    zg = _logit(p_gnn_va)
    best_w, best_pr = 0.0, -1.0
    for w in [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        p = _sigmoid((1.0 - w) * zl + w * zg)
        pr = float(average_precision_score(y_va, p))
        if pr > best_pr:
            best_pr = pr
            best_w = w
    return best_w


def build_elliptic_lr_features(
    steps: np.ndarray,
    y: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    rel: np.ndarray,
    label_delay: int = LABEL_DELAY,
    train_max_step: int = TRAIN_MAX_STEP,
    smoothing_k: float = 20.0,
) -> Tuple[np.ndarray, List[str]]:
    """Strictly causal B (delayed cause-effect) + C (2-3 hop graph) features on Elliptic++."""
    n = len(steps)
    # Build incoming adjacency lists strictly enforcing steps[u] <= steps[v] and u < v
    # (Wait: check if u < v whenever steps[u] < steps[v]; enforce steps[u] <= steps[v] and u != v;
    #  to guarantee acyclicity and zero future leakage, only keep edges with steps[u] < steps[v]
    #  OR (steps[u] == steps[v] and u < v).)
    mask = (steps[src] < steps[dst]) | ((steps[src] == steps[dst]) & (src < dst))
    s_e = src[mask]
    d_e = dst[mask]
    r_e = rel[mask]

    # Sort edges by dst for fast CSR indexing
    order = np.argsort(d_e, kind="mergesort")
    s_e = s_e[order]
    d_e = d_e[order]
    r_e = r_e[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, d_e + 1, 1)
    np.cumsum(indptr, out=indptr)

    # Precompute causal running prior per step s: using only steps <= min(s - label_delay, train_max_step)
    max_step = int(steps.max())
    step_pos = np.zeros(max_step + 1, dtype=np.float64)
    step_lab = np.zeros(max_step + 1, dtype=np.float64)
    for st in range(1, train_max_step + 1):
        m_st = (steps == st) & (y >= 0)
        step_lab[st] = float(m_st.sum())
        step_pos[st] = float((y[m_st] == 1).sum())
    cum_pos = np.cumsum(step_pos)
    cum_lab = np.cumsum(step_lab)

    prior_by_step = np.full(max_step + 1, 0.10, dtype=np.float64)
    for st in range(1, max_step + 1):
        cut = min(st - label_delay, train_max_step)
        if cut >= 1 and cum_lab[cut] > 0:
            prior_by_step[st] = (cum_pos[cut] + 2.0) / (cum_lab[cut] + 20.0)

    # Helper: for any step cut, is node u resolved-labeled / resolved-illicit?
    # Note: resolved only if y[u] >= 0 and steps[u] <= min(step_v - label_delay, train_max_step)
    names = [
        # Group B (12 features)
        "b_in_deg_strict_past",
        "b_lag_min",
        "b_lag_max",
        "b_lag_mean",
        "b_lag_std",
        "b_lag_span",
        "b_dormancy_wakeup",
        "b_old_pred_cnt",
        "b_1hop_delayed_illicit_cnt",
        "b_1hop_delayed_labeled_cnt",
        "b_1hop_delayed_illicit_rate",
        "b_1hop_delayed_illicit_min_lag",
        # Group C (12 features)
        "c_2hop_anc_cnt",
        "c_2hop_rel0_cnt",
        "c_2hop_rel1_cnt",
        "c_2hop_rel2_cnt",
        "c_2hop_illicit_cnt",
        "c_2hop_labeled_cnt",
        "c_2hop_illicit_rate",
        "c_2hop_decay_illicit",
        "c_3hop_anc_reach",
        "c_3hop_illicit_exposure",
        "c_3hop_illicit_max",
        "c_2hop_lag_max",
    ]
    X_lr = np.zeros((n, len(names)), dtype=np.float32)

    # Precompute 1-hop degree and 2-hop structural counts per node (strictly causal, label-free)
    deg1 = np.diff(indptr).astype(np.float32)
    deg2_struct = np.zeros(n, dtype=np.float32)

    # Process step by step in chronological order so 3-hop aggregation can use predecessor 2-hop stats
    # Wait: for 3-hop delayed illicit exposure at node v (step s_v), labels must satisfy
    # steps[anc] <= min(s_v - label_delay, train_max_step).
    # For any predecessor u of v, steps[u] <= s_v, so u's own cutoff min(s_u - label_delay, train_max_step)
    # is ALREADY <= min(s_v - label_delay, train_max_step)! That means aggregating u's delayed 2-hop
    # illicit stats is AUTOMATICALLY strictly causal and respects v's label_delay!
    node_2hop_ill_rate = np.zeros(n, dtype=np.float32)
    node_2hop_ill_cnt = np.zeros(n, dtype=np.float32)

    # Order nodes by (steps, node_id) so all predecessors (steps[u] < steps[v] or (== and u < v)) come first
    node_order = np.lexsort((np.arange(n), steps))

    for v in node_order:
        a = indptr[v]
        b = indptr[v + 1]
        sv = int(steps[v])
        prior = prior_by_step[sv]
        cut = min(sv - label_delay, train_max_step)

        if a == b:
            X_lr[v, 10] = prior
            X_lr[v, 18] = prior
            node_2hop_ill_rate[v] = prior
            continue

        preds = s_e[a:b]
        rels = r_e[a:b]
        p_steps = steps[preds]
        lags = sv - p_steps

        # Group B: strictly past lags
        strict_m = lags > 0
        n_strict = int(strict_m.sum())
        X_lr[v, 0] = float(n_strict)
        if n_strict > 0:
            sl = lags[strict_m].astype(np.float64)
            lmin = float(sl.min())
            lmax = float(sl.max())
            X_lr[v, 1] = lmin
            X_lr[v, 2] = lmax
            X_lr[v, 3] = float(sl.mean())
            X_lr[v, 4] = float(sl.std())
            X_lr[v, 5] = lmax - lmin
            X_lr[v, 6] = 1.0 if (lmax >= 5.0 and lmin <= 1.0) or (lmin >= 5.0) else 0.0
            X_lr[v, 7] = float((sl >= 5.0).sum())

        # Group B: 1-hop delayed confirmed illicit
        if cut >= 1:
            res_m = (p_steps <= cut) & (y[preds] >= 0)
            lab1 = int(res_m.sum())
            ill1 = int((y[preds[res_m]] == 1).sum()) if lab1 > 0 else 0
            X_lr[v, 8] = float(ill1)
            X_lr[v, 9] = float(lab1)
            X_lr[v, 10] = float((ill1 + smoothing_k * prior) / (lab1 + smoothing_k))
            if ill1 > 0:
                ill_lags = lags[res_m][y[preds[res_m]] == 1]
                X_lr[v, 11] = float(ill_lags.min())
        else:
            X_lr[v, 10] = prior

        # Group C: 2-hop ancestors (cap per-node predecessors to 32 for bounded runtime)
        preds_cap = preds[:32]
        rels_cap = rels[:32]
        anc2_list = []
        r0 = r1 = r2 = 0
        for u, ru in zip(preds_cap, rels_cap):
            ua = indptr[u]
            ub = indptr[u + 1]
            if ua == ub:
                continue
            u_preds = s_e[ua:min(ub, ua + 32)]
            cnt_u = len(u_preds)
            if ru == 0:
                r0 += cnt_u
            elif ru == 1:
                r1 += cnt_u
            else:
                r2 += cnt_u
            anc2_list.append(u_preds)

        if anc2_list:
            anc2 = np.unique(np.concatenate(anc2_list))
            n_anc2 = len(anc2)
            deg2_struct[v] = float(n_anc2)
            X_lr[v, 12] = np.log1p(n_anc2)
            X_lr[v, 13] = np.log1p(r0)
            X_lr[v, 14] = np.log1p(r1)
            X_lr[v, 15] = np.log1p(r2)
            anc2_steps = steps[anc2]
            X_lr[v, 23] = float((sv - anc2_steps).max())

            if cut >= 1:
                res2 = (anc2_steps <= cut) & (y[anc2] >= 0)
                lab2 = int(res2.sum())
                if lab2 > 0:
                    y2 = y[anc2[res2]]
                    ill2_m = (y2 == 1)
                    ill2 = int(ill2_m.sum())
                    X_lr[v, 16] = float(ill2)
                    X_lr[v, 17] = float(lab2)
                    rate2 = float((ill2 + smoothing_k * prior) / (lab2 + smoothing_k))
                    X_lr[v, 18] = rate2
                    if ill2 > 0:
                        ill2_lags = sv - anc2_steps[res2][ill2_m]
                        X_lr[v, 19] = float(np.exp(-0.1 * ill2_lags).sum())
                    node_2hop_ill_rate[v] = rate2
                    node_2hop_ill_cnt[v] = float(ill2)
                else:
                    X_lr[v, 18] = prior
                    node_2hop_ill_rate[v] = prior
            else:
                X_lr[v, 18] = prior
                node_2hop_ill_rate[v] = prior
        else:
            X_lr[v, 18] = prior
            node_2hop_ill_rate[v] = prior

        # Group C: 3-hop reach & delayed illicit exposure via 1-hop predecessors' 2-hop stats
        reach3 = float(deg2_struct[preds].sum())
        X_lr[v, 20] = np.log1p(reach3)
        X_lr[v, 21] = float(0.5 * node_2hop_ill_cnt[preds].sum())
        X_lr[v, 22] = float(node_2hop_ill_rate[preds].max())

    return X_lr, names


def build_chronological_oof_causal(
    X: np.ndarray,
    steps: np.ndarray,
    y: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Expanding-window chronological OOF causal logits on train steps 1..29 (blocks B1..B4)."""
    # Split steps 1..29 into 5 chronological blocks: [1-6], [7-12], [13-18], [19-23], [24-29]
    block_edges = [(1, 6), (7, 12), (13, 18), (19, 23), (24, 29)]
    n = len(y)
    oof_logits = np.zeros(n, dtype=np.float64)
    oof_mask = np.zeros(n, dtype=bool)
    for k in range(1, len(block_edges)):
        tr_max = block_edges[k - 1][1]
        pr_lo, pr_hi = block_edges[k]
        m_tr = (steps <= tr_max) & (y >= 0)
        m_pr = (steps >= pr_lo) & (steps <= pr_hi) & (y >= 0)
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=seed + 100 * k, n_jobs=THREADS, verbose=-1,
        )
        clf.fit(X[m_tr], y[m_tr])
        p_pr = clf.predict_proba(X[m_pr])[:, 1].astype(np.float64)
        oof_logits[m_pr] = _logit(p_pr)
        oof_mask[m_pr] = True
    return oof_logits, oof_mask


def build_prefix_graph(src: np.ndarray, dst: np.ndarray, dt: np.ndarray, n_end: int) -> Tuple[torch.Tensor, torch.Tensor]:
    m = (src < n_end) & (dst < n_end)
    ei = torch.tensor(np.stack([src[m], dst[m]], axis=0), dtype=torch.long)
    et = torch.tensor(dt[m], dtype=torch.float32)
    return ei, et


def train_gru_elliptic(
    x_tr: torch.Tensor, ei_tr: torch.Tensor, et_tr: torch.Tensor, tr_lab_idx: torch.Tensor, y_tr: torch.Tensor,
    x_va: torch.Tensor, ei_va: torch.Tensor, et_va: torch.Tensor, va_lab_idx: torch.Tensor, y_va: np.ndarray,
    x_all: torch.Tensor, ei_all: torch.Tensor, et_all: torch.Tensor,
    k_recent: int, seed: int,
) -> Tuple[np.ndarray, TemporalGRUGNN]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TemporalGRUGNN(
        in_dim=x_tr.size(1), hidden_dim=64, out_dim=2, num_layers=2,
        dropout=0.1, k_recent=k_recent, bidirectional=False, init_lambda=1.0,
    )
    n_pos = float((y_tr == 1).sum())
    n_neg = float((y_tr == 0).sum())
    weight = torch.tensor([1.0, min(n_neg / max(n_pos, 1.0), 15.0)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_pr, best_state = -1.0, None
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        logits = model(x_tr, ei_tr, -et_tr, query_time=0.0, time_scale=1.0)
        loss = crit(logits[tr_lab_idx], y_tr)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if (ep + 1) % 3 == 0 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                va_logits = model(x_va, ei_va, -et_va, query_time=0.0, time_scale=1.0)
                va_p = torch.softmax(va_logits[va_lab_idx], dim=-1)[:, 1].numpy()
                pr = float(average_precision_score(y_va, va_p))
                if pr > best_pr:
                    best_pr = pr
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_logits = model(x_all, ei_all, -et_all, query_time=0.0, time_scale=1.0)
        all_p = torch.softmax(all_logits, dim=-1)[:, 1].numpy().astype(np.float64)
    return all_p, model


def main():
    t0 = time.time()
    log("Loading Elliptic++ cache...")
    d = np.load(CACHE, allow_pickle=True)
    steps = d["steps"]
    y = d["y"]
    X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    src = d["src"].astype(np.int64)
    dst = d["dst"].astype(np.int64)
    dt = d["dt"].astype(np.float32)
    rel = d["rel"].astype(np.int8)
    d.close()

    n = len(y)
    n29 = int((steps <= 29).sum())
    n34 = int((steps <= 34).sum())
    tr_lab = (steps <= 29) & (y >= 0)
    va_lab = (steps >= 30) & (steps <= 34) & (y >= 0)
    te_lab = (steps >= 35) & (y >= 0)
    y_tr, y_va, y_te = y[tr_lab], y[va_lab], y[te_lab]
    t_te = steps[te_lab]

    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)

    # 1. Build strictly causal B + C long-range features
    tf0 = time.time()
    log("Building strictly causal B + C long-range features on Elliptic++...")
    X_lr, lr_names = build_elliptic_lr_features(steps, y, src, dst, rel)
    log(f"Built {X_lr.shape[1]} long-range B+C features in {time.time()-tf0:.1f}s")

    # Gate 1f: future perturbation + label-delay perturbation
    log("Running Leak Gate 1f (future & label-delay perturbation)...")
    y_pert_future = y.copy()
    y_pert_future[steps >= 35] = 1 - np.clip(y_pert_future[steps >= 35], 0, 1)
    X_lr_fut, _ = build_elliptic_lr_features(steps, y_pert_future, src, dst, rel)
    delta_future = float(np.max(np.abs(X_lr[:n34] - X_lr_fut[:n34])))

    # Label-delay probe: perturb labels at steps >= 24 (within label_delay=2 of step 25)
    y_pert_delay = y.copy()
    m_del = (steps >= 24) & (y_pert_delay >= 0)
    y_pert_delay[m_del] = 1 - y_pert_delay[m_del]
    X_lr_del, _ = build_elliptic_lr_features(steps, y_pert_delay, src, dst, rel)
    delta_delay = float(np.max(np.abs(X_lr[steps <= 25] - X_lr_del[steps <= 25])))
    del X_lr_fut, X_lr_del
    gc.collect()
    log(f"Gate 1f: max_delta_future={delta_future}, max_delta_label_delay={delta_delay}")
    assert delta_future == 0.0 and delta_delay == 0.0, "Gate 1f FAILED!"

    # 2. Load rg80 baseline reference FA counts (exact match with rg80)
    with open(RG80_JSON) as f:
        rg80 = json.load(f)
    lgbm_ref_overall_fa = int(round(np.mean([r["val95_overall_fa_count"] for r in rg80["models"]["lightgbm_causal"]["per_seed"]])))
    lgbm_ref_calm_fa = int(round(np.mean([r["val95_calm_fa_count"] for r in rg80["models"]["lightgbm_causal"]["per_seed"]])))
    log(f"rg80 reference LightGBM FA counts: overall={lgbm_ref_overall_fa}, calm={lgbm_ref_calm_fa}")

    # 3. Run 5 seeds: Stage-1 LightGBM + chronological OOF -> Stage-2 LongRangeResidualStage
    scaler = StandardScaler()
    scaler.fit(X[:n29])
    Xs = np.clip(scaler.transform(X), -10.0, 10.0).astype(np.float32)
    x_tr_t = torch.tensor(Xs[:n29], dtype=torch.float32)
    x_va_t = torch.tensor(Xs[:n34], dtype=torch.float32)
    x_all_t = torch.tensor(Xs, dtype=torch.float32)
    ei_tr, et_tr = build_prefix_graph(src, dst, dt, n29)
    ei_va, et_va = build_prefix_graph(src, dst, dt, n34)
    ei_all, et_all = build_prefix_graph(src, dst, dt, n)
    tr_lab_idx = torch.tensor(np.where(tr_lab[:n29])[0], dtype=torch.long)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    va_lab_idx = torch.tensor(np.where(va_lab[:n34])[0], dtype=torch.long)

    cfg_guard = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                                   val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)

    s2_only_val, s2_only_te = [], []
    full_val, full_te = [], []
    alphas, val_pr1s, val_pr2s, k20_ws = [], [], [], []
    gate2_res = None

    partial_path = OUT / "elliptic_partial.json"
    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        # Exact Stage-1 LightGBM (same hyperparams as run_elliptic.py)
        clf = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=seed, n_jobs=THREADS, verbose=-1,
        )
        clf.fit(X[tr_lab], y_tr, eval_set=[(X[va_lab], y_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
        p_lg_full = clf.predict_proba(X)[:, 1].astype(np.float64)

        # Chronological OOF logits on train
        oof_logits, oof_mask = build_chronological_oof_causal(X, steps, y, seed)

        # Stage-2 LongRangeResidualStage (from repo src/hybrid_fraud/models/long_range.py)
        lr_cfg = LongRangeConfig(
            enabled=True, feature_groups=("B", "C"), label_delay=float(LABEL_DELAY),
            max_hops=3, random_state=seed,
        )
        stage2 = LongRangeResidualStage(lr_cfg).fit(
            X_lr[oof_mask], y[oof_mask], oof_logits[oof_mask],
            X_lr[va_lab], y_va, _logit(p_lg_full[va_lab]),
            inputs_are_logits=True,
        )
        p_s2_full = stage2.predict_proba(X_lr, _logit(p_lg_full), inputs_are_logits=True)
        alphas.append(float(stage2.alpha_))
        val_pr1s.append(float(stage2.val_pr_stage1_))
        val_pr2s.append(float(stage2.val_pr_stage2_))
        s2_only_val.append(p_s2_full[va_lab])
        s2_only_te.append(p_s2_full[te_lab])

        # K=20 GRU + CalmPeriodGuard (with Stage-2 as calm-period base)
        p_k20, _ = train_gru_elliptic(
            x_tr_t, ei_tr, et_tr, tr_lab_idx, y_tr_t,
            x_va_t, ei_va, et_va, va_lab_idx, y_va,
            x_all_t, ei_all, et_all, k_recent=20, seed=seed,
        )
        w20 = tune_fusion_weight(p_s2_full[va_lab], p_k20[va_lab], y_va)
        p_fus20 = _sigmoid((1.0 - w20) * _logit(p_s2_full) + w20 * _logit(p_k20))
        k20_ws.append(w20)

        guard = BS.CalmPeriodGuard(cfg_guard).fit(p_s2_full[va_lab], p_fus20[va_lab])
        s_seq = guard.score(p_s2_full[n29:], p_fus20[n29:])
        va_off = va_lab[n29:]
        te_off = te_lab[n29:]
        full_val.append(s_seq[va_off])
        full_te.append(s_seq[te_off])

        if idx == 0:
            probes = [100, 1000, n34 - n29 + 100, n34 - n29 + 5000, n - n29 - 1000]
            gate2_res = BS.verify_guard_causality(guard, p_s2_full[n29:], p_fus20[n29:], probes)

        log(
            f"  Seed {seed} ({time.time()-ts0:.1f}s): alpha={stage2.alpha_:.3f} "
            f"(Val PR {stage2.val_pr_stage1_:.5f}->{stage2.val_pr_stage2_:.5f}), "
            f"w20={w20:.2f}, Test PR s2={average_precision_score(y_te, p_s2_full[te_lab]):.5f}, "
            f"full={average_precision_score(y_te, full_te[-1]):.5f}"
        )
        with open(partial_path, "w") as pf:
            json.dump({"done_seeds": SEEDS[: idx + 1], "alphas": alphas, "k20_ws": k20_ws}, pf)

    s2_res = BS.score_model_seeds(SEEDS, s2_only_val, s2_only_te, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa)
    full_res = BS.score_model_seeds(SEEDS, full_val, full_te, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa)

    wins = {
        "full_vs_lgbm_top5": BS.count_seed_wins(full_res, rg80["models"]["lightgbm_causal"], "top5_frauds_caught", True),
        "full_vs_k20guard_top5": BS.count_seed_wins(full_res, rg80["models"]["new_gru_k20_guard"], "top5_frauds_caught", True),
        "full_vs_k5_top5": BS.count_seed_wins(full_res, rg80["models"]["prev_gru_k5_no_guard"], "top5_frauds_caught", True),
        "full_vs_lgbm_prauc": BS.count_seed_wins(full_res, rg80["models"]["lightgbm_causal"], "pr_auc", True),
        "full_vs_k20guard_prauc": BS.count_seed_wins(full_res, rg80["models"]["new_gru_k20_guard"], "pr_auc", True),
    }

    out = {
        "dataset": "Elliptic++",
        "elapsed_seconds": round(time.time() - t0, 1),
        "seeds": SEEDS,
        "valid_feature_groups": ["B", "C"],
        "omitted_feature_groups": ["A (one-time Bitcoin transaction nodes have no recurring account rhythm)"],
        "lr_feature_names": lr_names,
        "label_delay_steps": LABEL_DELAY,
        "tuned_val_params": {
            "alphas": alphas,
            "alpha_mean": float(np.mean(alphas)),
            "val_pr_stage1": val_pr1s,
            "val_pr_stage2": val_pr2s,
            "k20_fusion_weights": k20_ws,
        },
        "leak_gates": {
            "gate1f_features": {
                "gate1f_pass": bool(delta_future == 0.0 and delta_delay == 0.0),
                "max_delta_future_perturbation": delta_future,
                "max_delta_label_delay_perturbation": delta_delay,
            },
            "gate2_guard_causality": gate2_res,
        },
        "models": {
            "lightgbm_causal": rg80["models"]["lightgbm_causal"],
            "prev_gru_k5_no_guard": rg80["models"]["prev_gru_k5_no_guard"],
            "new_gru_k20_guard": rg80["models"]["new_gru_k20_guard"],
            "stage2_longrange_only": s2_res,
            "full_arch_longrange_k20_guard": full_res,
        },
        "seed_wins": wins,
    }
    with open(OUT / "elliptic_full_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== ELLIPTIC++ FULL ARCHITECTURE (5 seeds) ===")
    for name in ["lightgbm_causal", "prev_gru_k5_no_guard", "new_gru_k20_guard", "stage2_longrange_only", "full_arch_longrange_k20_guard"]:
        s = out["models"][name]["summary"]
        print(f"{name:30s} | Top5={s['top5_frauds_caught']['mean']:6.2f} | /100={s['top5_frauds_per_100_alerts']['mean']:5.2f} "
              f"| AllFA={s['overall_fa_per_1k_normal']['mean']:5.2f} | CalmFA={s['calm_fa_per_1k_normal']['mean']:5.2f} "
              f"| @LGBM_All={s['frauds_caught_at_lgbm_overall_fa']['mean']:5.1f} | PR={s['pr_auc']['mean']:.5f}")
    print("Alphas:", alphas, "Wins:", wins)


if __name__ == "__main__":
    main()
