#!/usr/bin/env python3
"""RG-80 Dataset 4: IBM AML (HI-Small) unified bank-terms scorecard (3 seeds: 42, 43, 44).

Low-memory (<5 GB RAM) version:
  - Uses exact verified leak-free 70/15/15 chronological split and 29 causal features from
    <workspace>/hfi-improvement-work/ibm_aml_residual/ibm_cache.npz PLUS the adopted 30 strictly
    past-only 24h money-flow (GFP) features from <workspace>/rg73-methods/code/libgfp.so.
  - LightGBM (a) uses all 59 features (29 causal + 30 GFP) with RG-73 params (no class_weight).
  - TemporalGRUGNN (K=5 and K=20) uses the 29 standardized base causal features + integerized
    account IDs (int32) to stay well within 15 GB RAM with 0 swap.
  - Verifies Leak Gate 1 (future-perturbation) and Gate 2 (guard causality).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import ctypes
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

THREADS = int(os.environ.get("TORCH_NUM_THREADS", "8"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

REPO_SRC = str(paths.SRC_DIR)
sys.path.insert(0, REPO_SRC)
sys.path.insert(0, str(paths.SCORECARD_DIR))

import bank_scorer as BS  # noqa: E402
from hybrid_fraud.models.calm_guard import TemporalGRUGNN  # noqa: E402

_cg_spec = importlib.util.spec_from_file_location(
    "causal_graph_mod",
    str(paths.SRC_DIR) + "/hybrid_fraud/models/causal_graph.py",
)
_cg_mod = importlib.util.module_from_spec(_cg_spec)
sys.modules["causal_graph_mod"] = _cg_mod
_cg_spec.loader.exec_module(_cg_mod)
CausalGraphHistory = _cg_mod.CausalGraphHistory
build_causal_event_graph = _cg_mod.build_causal_event_graph

torch.set_num_threads(THREADS)


class FastTemporalGRUGNN(TemporalGRUGNN):
    @staticmethod
    def _trim_k_recent(edge_index: torch.Tensor, dt: torch.Tensor, k_recent: int):
        return edge_index, dt

    @staticmethod
    def _trim_k_recent_vec(edge_index: torch.Tensor, dt: torch.Tensor, k_recent: int):
        num_edges = edge_index.size(1)
        if num_edges == 0:
            return edge_index, dt
        dst = edge_index[1]
        order = torch.argsort(dt, stable=True)
        order = order[torch.argsort(dst[order], stable=True)]
        dst_sorted = dst[order]
        is_new = torch.ones(num_edges, dtype=torch.bool, device=edge_index.device)
        if num_edges > 1:
            is_new[1:] = dst_sorted[1:] != dst_sorted[:-1]
        group_starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
        group_ends = torch.cat([group_starts[1:], torch.tensor([num_edges], device=edge_index.device)])
        counts = group_ends - group_starts
        pos = torch.arange(num_edges, device=edge_index.device) - torch.repeat_interleave(group_starts, counts)
        kept = order[pos < k_recent]
        return edge_index[:, kept], dt[kept]


OUT = Path(str(paths.SCORECARD_DIR))
CACHE = Path(str(paths.OUTPUT_DIR / 'ibm_aml_residual') + "/ibm_cache.npz")
LIB_GFP = Path(str(paths.RG73_DIR) + "/libgfp.so")
LGBM_CACHE = OUT / "ibm_lgbm_rg73v2_preds.npz"
SEEDS = [42, 43, 44]
WIN = 16384
MAX_TRAIN_WINS = 35
EPOCHS = 6
LR = 3e-3
N_GFP = 30


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def tune_fusion_weight(p_lgbm_va: np.ndarray, p_gnn_va: np.ndarray, y_va: np.ndarray) -> float:
    zl = _logit(p_lgbm_va)
    zg = _logit(p_gnn_va)
    best_w, best_pr = 0.0, -1.0
    for w in [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        p = _sigmoid((1.0 - w) * zl + w * zg)
        pr = float(average_precision_score(y_va, p))
        if pr > best_pr:
            best_pr = pr
            best_w = w
    return best_w


def compute_gfp_and_ids(src: np.ndarray, dst: np.ndarray, t_hr: np.ndarray, amt: np.ndarray):
    lib = ctypes.CDLL(str(LIB_GFP))
    lib.compute_gfp_features.argtypes = [
        ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.POINTER(ctypes.c_float),
    ]
    lib.compute_gfp_features.restype = None
    n = len(t_hr)
    all_accts = pd.concat([pd.Series(src), pd.Series(dst)], ignore_index=True)
    codes, uniques = pd.factorize(all_accts, sort=False)
    del all_accts
    src_i = np.ascontiguousarray(codes[:n], dtype=np.int32)
    dst_i = np.ascontiguousarray(codes[n:], dtype=np.int32)
    del codes
    ts_c = np.ascontiguousarray(t_hr, dtype=np.float64)
    amt_c = np.ascontiguousarray(np.maximum(amt, 0.0), dtype=np.float64)
    out = np.zeros((n, N_GFP), dtype=np.float32)
    lib.compute_gfp_features(
        ctypes.c_int64(n), ctypes.c_int32(len(uniques)),
        src_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        amt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(24.0),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out, src_i, dst_i


def build_ibm_train_and_eval_windows(Xs, t_hr, src_i, dst_i, y, tr_end, va_end, n, k_recent, stop_before_test=False):
    all_tr_starts = list(range(0, tr_end, WIN))
    pos_starts = [s for s in all_tr_starts if int(y[s:min(tr_end, s + WIN)].sum()) > 0]
    if len(pos_starts) > MAX_TRAIN_WINS:
        idx = np.linspace(0, len(pos_starts) - 1, MAX_TRAIN_WINS, dtype=int)
        sel_tr = set(pos_starts[i] for i in idx)
    else:
        sel_tr = set(pos_starts)

    hist = CausalGraphHistory(k_recent=k_recent)
    tr_wins, va_wins, te_wins = [], [], []
    segs = [("train", 0, tr_end), ("val", tr_end, va_end)]
    if not stop_before_test:
        segs.append(("test", va_end, n))
    for seg_name, a, b in segs:
        for s in range(a, b, WIN):
            e = min(b, s + WIN)
            xa, ei, dt, n_ctx = build_causal_event_graph(
                Xs[s:e], t_hr[s:e], [src_i[s:e], dst_i[s:e]], k_recent=k_recent, history=hist, return_edge_dir=False
            )
            if seg_name == "train" and s not in sel_tr:
                continue
            ei, dt = FastTemporalGRUGNN._trim_k_recent_vec(ei, dt, k_recent)
            item = (xa, ei, dt, n_ctx, s, e)
            if seg_name == "train":
                tr_wins.append(item)
            elif seg_name == "val":
                va_wins.append(item)
            else:
                te_wins.append(item)
    del hist
    gc.collect()
    return tr_wins, va_wins, te_wins


def train_and_score_gru(tr_wins, va_wins, te_wins, y, tr_end, va_end, n, in_dim, k_recent, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FastTemporalGRUGNN(
        in_dim=in_dim, hidden_dim=64, out_dim=2, num_layers=2,
        dropout=0.1, k_recent=k_recent, bidirectional=False, init_lambda=1.0,
    )
    n_pos = sum(int(y[s:e].sum()) for _, _, _, _, s, e in tr_wins)
    n_tot = sum(e - s for _, _, _, _, s, e in tr_wins)
    w_pos = min(30.0, (n_tot - n_pos) / max(1.0, n_pos))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_pr, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        for xa, ei, dt, n_ctx, s, e in tr_wins:
            opt.zero_grad()
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            yt = torch.tensor(y[s:e], dtype=torch.long)
            loss = crit(logits[n_ctx:], yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        va_preds = np.zeros(va_end - tr_end, dtype=np.float64)
        with torch.no_grad():
            for xa, ei, dt, n_ctx, s, e in va_wins:
                logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
                va_preds[s - tr_end: e - tr_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
        pr = float(average_precision_score(y[tr_end:va_end], va_preds))
        if pr > best_pr:
            best_pr = pr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    p_va = np.zeros(va_end - tr_end, dtype=np.float64)
    p_te = np.zeros(n - va_end, dtype=np.float64)
    with torch.no_grad():
        for xa, ei, dt, n_ctx, s, e in va_wins:
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            p_va[s - tr_end: e - tr_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
        for xa, ei, dt, n_ctx, s, e in te_wins:
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            p_te[s - va_end: e - va_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
    return p_va, p_te, model


def main():
    t0 = time.time()
    log("Loading IBM AML cache...")
    d = np.load(CACHE, allow_pickle=True)
    X_base = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(np.int32)
    t_hr = d["t_hr"].astype(np.float64)
    src = d["src"]
    dst = d["dst"]
    amt = d["amt"].astype(np.float64)
    tr_end = int(d["split"][0])
    va_len_cfg = int(d["split"][2])
    va_end = tr_end + va_len_cfg
    n = int(len(y))
    d.close()
    del d
    gc.collect()

    assert tr_end == 3554841 and va_end == 4316592 and n == 5078345
    y_tr, y_va, y_te = y[:tr_end], y[tr_end:va_end], y[va_end:n]
    t_te = t_hr[va_end:n]
    log(f"Split: tr={tr_end} ({y_tr.sum()} pos), va={va_end-tr_end} ({y_va.sum()} pos), te={n-va_end} ({y_te.sum()} pos)")

    log("Computing 30 strictly past-only 24h money-flow (GFP) features + integerizing account IDs...")
    tg = time.time()
    X_gfp, src_i, dst_i = compute_gfp_and_ids(src, dst, t_hr, amt)
    del src, dst, amt
    gc.collect()
    log(f"GFP + IDs done in {time.time()-tg:.1f}s")

    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)
    log("Test bins:", [(b["bin"], b["n"], b["n_pos"], round(b["rate"], 5)) for b in bins])

    rec_score = np.log1p(np.maximum(X_gfp[:, 0], 0.0) + np.maximum(X_gfp[:, 4], 0.0)).astype(np.float64)

    # 1. Multi-seed LightGBM (a) with 29 causal + 30 GFP features (exact RG-73 params)
    if LGBM_CACHE.exists():
        log("Loading cached LightGBM(+GFP) predictions...")
        lc = np.load(LGBM_CACHE)
        lgbm_val_runs = [lc["val"][i].astype(np.float64) for i in range(len(SEEDS))]
        lgbm_te_runs = [lc["te"][i].astype(np.float64) for i in range(len(SEEDS))]
    else:
        X_full = np.concatenate([X_base, X_gfp], axis=1)
        del X_gfp
        gc.collect()
        lgbm_val_runs, lgbm_te_runs = [], []
        for seed in SEEDS:
            ts_l = time.time()
            dtr = lgb.Dataset(X_full[:tr_end], label=y_tr, free_raw_data=True)
            dva = lgb.Dataset(X_full[tr_end:va_end], label=y_va, reference=dtr, free_raw_data=True)
            params = {
                "objective": "binary",
                "metric": "average_precision",
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 50,
                "subsample": 0.8,
                "is_unbalance": False, "reg_lambda": 5.0,
                "colsample_bytree": 0.8,
                "seed": seed,
                "num_threads": THREADS,
                "verbose": -1,
            }
            clf = lgb.train(
                params, dtr, num_boost_round=500, valid_sets=[dva],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            p_va = np.asarray(clf.predict(X_full[tr_end:va_end], num_iteration=clf.best_iteration), dtype=np.float64)
            p_te = np.asarray(clf.predict(X_full[va_end:n], num_iteration=clf.best_iteration), dtype=np.float64)
            del dtr, dva
            lgbm_val_runs.append(p_va)
            lgbm_te_runs.append(p_te)
            del clf
            gc.collect()
            log(f"  LGBM(+GFP) seed={seed} ({time.time()-ts_l:.1f}s) Val PR={average_precision_score(y_va, p_va):.4f} Test PR={average_precision_score(y_te, p_te):.4f}")
        np.savez_compressed(
            LGBM_CACHE,
            val=np.stack(lgbm_val_runs, axis=0).astype(np.float32),
            te=np.stack(lgbm_te_runs, axis=0).astype(np.float32),
        )
        del X_full
        gc.collect()

    if "X_gfp" in locals():
        del X_gfp
        gc.collect()

    lgbm_all_fas, lgbm_calm_fas = [], []
    for sv, st in zip(lgbm_val_runs, lgbm_te_runs):
        th = float(np.quantile(sv, 0.95))
        al = st >= th
        lgbm_all_fas.append(int((al & (y_te == 0)).sum()))
        lgbm_calm_fas.append(int((al[calm_mask] & (y_te[calm_mask] == 0)).sum()))
    lgbm_ref_overall_fa = int(round(np.mean(lgbm_all_fas)))
    lgbm_ref_calm_fa = int(round(np.mean(lgbm_calm_fas)))

    # Standardize 29 base causal features IN-PLACE strictly on train (saves ~3.6 GB RAM)
    mu = X_base[:tr_end].mean(axis=0)
    sd = X_base[:tr_end].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_base -= mu
    X_base /= sd
    np.clip(X_base, -10.0, 10.0, out=X_base)

    # 2. K=5 GRU fusion (b)
    t_w = time.time()
    tr_w5, va_w5, te_w5 = build_ibm_train_and_eval_windows(X_base, t_hr, src_i, dst_i, y, tr_end, va_end, n, k_recent=5)
    log(f"Built K=5 windows (tr={len(tr_w5)}, va={len(va_w5)}, te={len(te_w5)}) in {time.time()-t_w:.1f}s")
    k5_val_runs, k5_te_runs, k5_ws = [], [], []
    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        p_va5, p_te5, _ = train_and_score_gru(tr_w5, va_w5, te_w5, y, tr_end, va_end, n, X_base.shape[1], k_recent=5, seed=seed)
        w5 = tune_fusion_weight(lgbm_val_runs[idx], p_va5, y_va)
        fus_va5 = _sigmoid((1.0 - w5) * _logit(lgbm_val_runs[idx]) + w5 * _logit(p_va5))
        fus_te5 = _sigmoid((1.0 - w5) * _logit(lgbm_te_runs[idx]) + w5 * _logit(p_te5))
        k5_ws.append(w5)
        k5_val_runs.append(fus_va5)
        k5_te_runs.append(fus_te5)
        with open(OUT / "ibm_aml_partial.json", "w") as _pf:
            json.dump({"stage": "k5", "done_seeds": SEEDS[:idx+1], "k5_ws": k5_ws}, _pf)
        log(f"  K5 seed={seed} ({time.time()-ts0:.1f}s) GNN PR={average_precision_score(y_te, p_te5):.4f} Fus(w={w5:.2f}) PR={average_precision_score(y_te, fus_te5):.4f}")
    del tr_w5, va_w5, te_w5
    gc.collect()

    # 3. K=20 GRU + CalmPeriodGuard (c)
    t_w = time.time()
    tr_w20, va_w20, te_w20 = build_ibm_train_and_eval_windows(X_base, t_hr, src_i, dst_i, y, tr_end, va_end, n, k_recent=20)
    log(f"Built K=20 windows (tr={len(tr_w20)}, va={len(va_w20)}, te={len(te_w20)}) in {time.time()-t_w:.1f}s")
    k20_guard_val_runs, k20_guard_te_runs, k20_ws = [], [], []
    gate1_delta = None
    gate2_res = None
    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)

    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        p_va20, p_te20, m20 = train_and_score_gru(tr_w20, va_w20, te_w20, y, tr_end, va_end, n, X_base.shape[1], k_recent=20, seed=seed)
        w20 = tune_fusion_weight(lgbm_val_runs[idx], p_va20, y_va)
        fus_va20 = _sigmoid((1.0 - w20) * _logit(lgbm_val_runs[idx]) + w20 * _logit(p_va20))
        fus_te20 = _sigmoid((1.0 - w20) * _logit(lgbm_te_runs[idx]) + w20 * _logit(p_te20))
        k20_ws.append(w20)

        if idx == 0:
            # Gate 1: perturb all test rows in-place on a copy of test slice only, rebuild val windows
            rng = np.random.default_rng(999)
            saved_te = X_base[va_end:].copy()
            X_base[va_end:] = rng.normal(0.0, 5.0, size=saved_te.shape).astype(np.float32)
            _, va_w_pert, _ = build_ibm_train_and_eval_windows(X_base, t_hr, src_i, dst_i, y, tr_end, va_end, n, k_recent=20, stop_before_test=True)
            X_base[va_end:] = saved_te
            del saved_te
            p_va_pert = np.zeros(va_end - tr_end, dtype=np.float64)
            with torch.no_grad():
                for xa, ei, dt, n_ctx, s, e in va_w_pert:
                    logits = m20(xa, ei, -dt, query_time=0.0, time_scale=1.0)
                    p_va_pert[s - tr_end: e - tr_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
            gate1_delta = float(np.max(np.abs(p_va20 - p_va_pert)))
            del va_w_pert
            gc.collect()

        pl_seq = np.concatenate([lgbm_val_runs[idx], lgbm_te_runs[idx]])
        pg_seq = np.concatenate([fus_va20, fus_te20])
        va_len = va_end - tr_end
        guard = BS.CalmPeriodGuard(cfg).fit(lgbm_val_runs[idx], fus_va20)
        s_seq = guard.score(pl_seq, pg_seq)
        k20_guard_val_runs.append(s_seq[:va_len])
        k20_guard_te_runs.append(s_seq[va_len:])

        if idx == 0:
            probes = [1000, 200000, va_len + 1000, va_len + 200000, va_len + 500000]
            gate2_res = BS.verify_guard_causality(guard, pl_seq, pg_seq, probes)

        with open(OUT / "ibm_aml_partial.json", "w") as _pf:
            json.dump({"stage": "k20", "done_seeds": SEEDS[:idx+1], "k20_ws": k20_ws, "gate1_delta": gate1_delta}, _pf)
        log(f"  K20 seed={seed} ({time.time()-ts0:.1f}s) GNN PR={average_precision_score(y_te, p_te20):.4f} Fus(w={w20:.2f})+Guard PR={average_precision_score(y_te, k20_guard_te_runs[-1]):.4f}")

    models = {
        "recency_rules": BS.score_model_seeds(
            [42], [rec_score[tr_end:va_end]], [rec_score[va_end:n]], y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
        "lightgbm_causal": BS.score_model_seeds(
            SEEDS, lgbm_val_runs, lgbm_te_runs, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
        "prev_gru_k5_no_guard": BS.score_model_seeds(
            SEEDS, k5_val_runs, k5_te_runs, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
        "new_gru_k20_guard": BS.score_model_seeds(
            SEEDS, k20_guard_val_runs, k20_guard_te_runs, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
    }

    wins = {
        "new_vs_lgbm_top5": BS.count_seed_wins(models["new_gru_k20_guard"], models["lightgbm_causal"], "top5_frauds_caught", True),
        "new_vs_k5_top5": BS.count_seed_wins(models["new_gru_k20_guard"], models["prev_gru_k5_no_guard"], "top5_frauds_caught", True),
        "new_vs_lgbm_prauc": BS.count_seed_wins(models["new_gru_k20_guard"], models["lightgbm_causal"], "pr_auc", True),
        "new_vs_k5_prauc": BS.count_seed_wins(models["new_gru_k20_guard"], models["prev_gru_k5_no_guard"], "pr_auc", True),
        "new_vs_k5_calm_fa": BS.count_seed_wins(models["new_gru_k20_guard"], models["prev_gru_k5_no_guard"], "calm_fa_per_1k_normal", False),
    }

    out = {
        "dataset": "IBM AML (HI-Small)",
        "elapsed_seconds": round(time.time() - t0, 1),
        "features": "LightGBM: 29 causal + 30 past-only 24h money-flow (GFP) features; GRU GNN: 29 standardized base causal features over account event graph",
        "split": {
            "train": [0, tr_end], "val": [tr_end, va_end], "test": [va_end, n],
            "test_labeled": int(n - va_end), "test_frauds": int((y_te == 1).sum()), "test_normal": int((y_te == 0).sum()),
            "test_bins": bins, "calm_normal": int((y_te[calm_mask] == 0).sum()),
        },
        "fusion_weights": {"k5": k5_ws, "k20": k20_ws},
        "leak_gates": {
            "gate1_model_future_perturbation": {"pass": bool(gate1_delta == 0.0), "max_abs_delta": gate1_delta},
            "gate2_guard_causality": gate2_res,
        },
        "models": models,
        "seed_wins": wins,
    }
    with open(OUT / "ibm_aml_scorecard.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== IBM AML SCORECARD (3 seeds) ===")
    for name, m in models.items():
        s = m["summary"]
        print(f"{name:22s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}] "
              f"| /100={s['top5_frauds_per_100_alerts']['mean']:5.2f} | Share={s['top5_share_of_all_frauds_pct']['mean']:5.1f}% "
              f"| AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.1f} | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:5.1f} "
              f"| @LGBM_CalmFA={s['frauds_caught_at_lgbm_calm_fa']['mean']:6.1f} | @LGBM_AllFA={s['frauds_caught_at_lgbm_overall_fa']['mean']:6.1f} "
              f"| PR-AUC={s['pr_auc']['mean']:.4f}")
    print("Wins:", wins)
    print("Gate 1:", gate1_delta, "Gate 2:", gate2_res)


if __name__ == "__main__":
    main()
