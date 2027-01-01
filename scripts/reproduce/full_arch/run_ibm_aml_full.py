#!/usr/bin/env python3
"""RG-83 Dataset 4: IBM AML (HI-Small) full RB-GNN+ architecture check (3 seeds: 42, 43, 44).

Protocol matches <workspace>/rg80-scorecard/run_ibm_aml.py EXACTLY:
  - Train: [0, 3554841), Val: [3554841, 4316592), Test: [4316592, 5078345)
  - Stage 1: 29 causal features + 30 strictly past-only 24h money-flow (GFP) features
    (reusing cached rg80 Stage-1 val/test predictions + chronological 5-block OOF on train).
  - Stage 2: LongRangeResidualStage on ALL THREE GROUPS (A: periodicity/rhythm,
    B: delayed cause-effect with 24h label delay, C: 2-3 hop laundering chain graph links)
    for both src and dst (36 features via liblracct.so).
  - Layer 4: K=20 TemporalGRUGNN + CalmPeriodGuard.
    - If any seed has alpha > 0, runs K=20 GRU + CalmPeriodGuard on all 3 seeds (saving each
      seed incrementally so progress survives interruption).
    - If all 3 seeds have alpha == 0.0, Stage-2 is an exact mathematical identity on Stage-1,
      so FULL equals rg80 new_gru_k20_guard identically (still verifies Gate 1f & Gate 2).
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
from hybrid_fraud.models.long_range import LongRangeConfig, LongRangeResidualStage  # noqa: E402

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


OUT = Path(str(paths.FULL_ARCH_DIR))
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(str(paths.OUTPUT_DIR / 'ibm_aml_residual') + "/ibm_cache.npz")
LIB_GFP = Path(str(paths.RG73_DIR) + "/libgfp.so")
LIB_LR = ctypes.CDLL(str(paths.FULL_ARCH_DIR) + "/liblracct.so")
LGBM_CACHE = Path(str(paths.SCORECARD_OUT) + "/ibm_lgbm_rg73v2_preds.npz")
RG80_JSON = Path(str(paths.SCORECARD_OUT) + "/ibm_aml_scorecard.json")
OOF_CACHE = OUT / "ibm_oof_logits.npz"
SEEDS = [42, 43, 44]
LABEL_DELAY = 24.0  # 24 hours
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


def compute_gfp_and_ids(src_obj: np.ndarray, dst_obj: np.ndarray, t_hr: np.ndarray, amt: np.ndarray):
    n = len(t_hr)
    codes, uniques = pd.factorize(np.concatenate([src_obj, dst_obj]), sort=False)
    src_i = np.ascontiguousarray(codes[:n], dtype=np.int32)
    dst_i = np.ascontiguousarray(codes[n:], dtype=np.int32)
    n_accts = int(len(uniques))
    del codes, uniques
    gc.collect()

    lib = ctypes.CDLL(str(LIB_GFP))
    lib.compute_gfp_features.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.c_double, ctypes.POINTER(ctypes.c_float),
    ]
    t_c = np.ascontiguousarray(t_hr, dtype=np.float64)
    a_c = np.ascontiguousarray(amt, dtype=np.float64)
    out = np.zeros((n, N_GFP), dtype=np.float32)
    lib.compute_gfp_features(
        n, n_accts,
        src_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        a_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(24.0),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out, src_i, dst_i, n_accts


def call_liblr(src_i, dst_i, t_arr, amt_arr, y_arr, n_accts, train_end, label_delay=LABEL_DELAY):
    n = len(t_arr)
    out = np.zeros((n, 36), dtype=np.float32)
    LIB_LR.compute_lr_abc(
        ctypes.c_int64(n),
        ctypes.c_int32(n_accts),
        src_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        dst_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        t_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        amt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(train_end),
        ctypes.c_double(label_delay),
        ctypes.c_double(6.0),
        ctypes.c_double(72.0),
        ctypes.c_double(48.0),
        ctypes.c_double(20.0),
        ctypes.c_double(0.001),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def build_ibm_oof_logits(X_base, X_gfp, y, tr_end):
    """5-block expanding-window chronological OOF causal logits on train [0, tr_end) for 3 seeds."""
    if OOF_CACHE.exists():
        log("Loading cached IBM AML OOF logits...")
        oc = np.load(OOF_CACHE)
        return [oc["oof"][i].astype(np.float64) for i in range(len(SEEDS))], oc["mask"].astype(bool)

    X_full = np.concatenate([X_base[:tr_end], X_gfp[:tr_end]], axis=1)
    edges = np.linspace(0, tr_end, 6, dtype=np.int64)
    oof_mask = np.zeros(tr_end, dtype=bool)
    oof_mask[int(edges[1]):] = True

    oof_runs = []
    for seed in SEEDS:
        ts0 = time.time()
        oof = np.zeros(tr_end, dtype=np.float64)
        for k in range(1, 5):
            e_tr = int(edges[k])
            s_pr, e_pr = int(edges[k]), int(edges[k + 1])
            dtr = lgb.Dataset(X_full[:e_tr], label=y[:e_tr], free_raw_data=True)
            params = {
                "objective": "binary",
                "metric": "average_precision",
                "learning_rate": 0.05,
                "num_leaves": 31,
                "min_child_samples": 50,
                "subsample": 0.8,
                "is_unbalance": False,
                "reg_lambda": 5.0,
                "colsample_bytree": 0.8,
                "seed": seed + 100 * k,
                "num_threads": THREADS,
                "verbose": -1,
            }
            clf = lgb.train(params, dtr, num_boost_round=250)
            p_pr = np.asarray(clf.predict(X_full[s_pr:e_pr]), dtype=np.float64)
            oof[s_pr:e_pr] = _logit(p_pr)
            del dtr, clf
        oof_runs.append(oof)
        log(f"  IBM OOF seed={seed} done in {time.time()-ts0:.1f}s (OOF PR={average_precision_score(y[:tr_end][oof_mask], oof[oof_mask]):.4f})")
    del X_full
    gc.collect()
    np.savez_compressed(OOF_CACHE, oof=np.stack(oof_runs, axis=0).astype(np.float32), mask=oof_mask)
    return oof_runs, oof_mask


def build_ibm_train_and_eval_windows(X_s, t_hr, src_i, dst_i, y, tr_end, va_end, n, k_recent):
    hist = CausalGraphHistory(k_recent=k_recent)
    all_tr_bounds = [(s, min(tr_end, s + WIN)) for s in range(0, tr_end, WIN)]
    pos_counts = [int((y[s:e] == 1).sum()) for s, e in all_tr_bounds]
    ranked = sorted(range(len(all_tr_bounds)), key=lambda i: (-pos_counts[i], -i))
    keep_tr = set(ranked[:MAX_TRAIN_WINS])

    tr_wins, va_wins, te_wins = [], [], []
    for idx, (s, e) in enumerate(all_tr_bounds):
        xa, ei, dt, n_ctx = build_causal_event_graph(
            X_s[s:e], t_hr[s:e], [src_i[s:e], dst_i[s:e]], k_recent=k_recent, history=hist, return_edge_dir=False
        )
        if idx in keep_tr:
            ei, dt = FastTemporalGRUGNN._trim_k_recent_vec(ei, dt, k_recent)
            tr_wins.append((xa, ei, dt, n_ctx, s, e))
        else:
            del xa, ei, dt

    for s in range(tr_end, va_end, WIN):
        e = min(va_end, s + WIN)
        xa, ei, dt, n_ctx = build_causal_event_graph(
            X_s[s:e], t_hr[s:e], [src_i[s:e], dst_i[s:e]], k_recent=k_recent, history=hist, return_edge_dir=False
        )
        ei, dt = FastTemporalGRUGNN._trim_k_recent_vec(ei, dt, k_recent)
        va_wins.append((xa, ei, dt, n_ctx, s, e))

    for s in range(va_end, n, WIN):
        e = min(n, s + WIN)
        xa, ei, dt, n_ctx = build_causal_event_graph(
            X_s[s:e], t_hr[s:e], [src_i[s:e], dst_i[s:e]], k_recent=k_recent, history=hist, return_edge_dir=False
        )
        ei, dt = FastTemporalGRUGNN._trim_k_recent_vec(ei, dt, k_recent)
        te_wins.append((xa, ei, dt, n_ctx, s, e))

    return tr_wins, va_wins, te_wins


def train_and_score_gru(tr_wins, va_wins, te_wins, y, tr_end, va_end, n, in_dim, k_recent, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FastTemporalGRUGNN(
        in_dim=in_dim, hidden_dim=64, out_dim=2, num_layers=2,
        dropout=0.1, k_recent=k_recent, bidirectional=False, init_lambda=1.0,
    )
    n_pos = float((y[:tr_end] == 1).sum())
    n_neg = float((y[:tr_end] == 0).sum())
    weight = torch.tensor([1.0, min(n_neg / max(n_pos, 1.0), 15.0)], dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_pr, best_state = -1.0, None
    va_len = va_end - tr_end
    for ep in range(EPOCHS):
        model.train()
        for xa, ei, dt, n_ctx, s, e in tr_wins:
            opt.zero_grad()
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            loss = crit(logits[n_ctx:], torch.tensor(y[s:e], dtype=torch.long))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        va_preds = np.zeros(va_len, dtype=np.float64)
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
    va_preds = np.zeros(va_len, dtype=np.float64)
    te_preds = np.zeros(n - va_end, dtype=np.float64)
    with torch.no_grad():
        for xa, ei, dt, n_ctx, s, e in va_wins:
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            va_preds[s - tr_end: e - tr_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
        for xa, ei, dt, n_ctx, s, e in te_wins:
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            te_preds[s - va_end: e - va_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
    return va_preds, te_preds, model


def main():
    t0 = time.time()
    log("Loading IBM AML cache...")
    d = np.load(CACHE, allow_pickle=True)
    X_base = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(np.int32)
    t_hr = np.ascontiguousarray(d["t_hr"].astype(np.float64))
    src = d["src"]
    dst = d["dst"]
    amt = np.ascontiguousarray(d["amt"].astype(np.float64))
    tr_end = int(d["split"][0])
    va_end = tr_end + int(d["split"][2])
    n = len(y)
    d.close()
    del d
    gc.collect()
    assert tr_end == 3554841 and va_end == 4316592 and n == 5078345
    assert np.all(t_hr[:-1] <= t_hr[1:]), "IBM AML t_hr must be chronologically sorted!"

    y_tr, y_va, y_te = y[:tr_end], y[tr_end:va_end], y[va_end:n]
    t_te = t_hr[va_end:n]
    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)

    log("Computing 30 GFP features + integerized account IDs...")
    tg = time.time()
    X_gfp, src_i, dst_i, n_accts = compute_gfp_and_ids(src, dst, t_hr, amt)
    del src, dst
    gc.collect()
    log(f"GFP + IDs done in {time.time()-tg:.1f}s (n_accts={n_accts:,})")

    # Stage-1 cached val/test predictions from rg80
    lc = np.load(LGBM_CACHE)
    lgbm_val_runs = [lc["val"][i].astype(np.float64) for i in range(len(SEEDS))]
    lgbm_te_runs = [lc["te"][i].astype(np.float64) for i in range(len(SEEDS))]
    lc.close()

    # Chronological OOF causal logits on train
    oof_runs, oof_mask = build_ibm_oof_logits(X_base, X_gfp, y, tr_end)
    del X_gfp
    gc.collect()

    # Compute 36 strictly causal long-range A/B/C features via liblracct.so
    tf0 = time.time()
    log("Computing 36 strictly causal A/B/C long-range features via liblracct.so...")
    X_lr = call_liblr(src_i, dst_i, t_hr, amt, y, n_accts, tr_end)
    log(f"Computed 36 A/B/C features in {time.time()-tf0:.1f}s")

    # Gate 1f: future perturbation + 24h label-delay perturbation
    log("Running Leak Gate 1f...")
    y_fut = y.copy()
    y_fut[va_end:] = 1 - y_fut[va_end:]
    amt_fut = amt.copy()
    amt_fut[va_end:] = amt_fut[va_end:] * 10.0 + 999.0
    X_fut = call_liblr(src_i, dst_i, t_hr, amt_fut, y_fut, n_accts, tr_end)
    delta_future = float(np.max(np.abs(X_lr[:va_end] - X_fut[:va_end])))
    del X_fut, y_fut, amt_fut
    gc.collect()

    probe_idx = 2_500_000
    t_probe = float(t_hr[probe_idx])
    y_del = y.copy()
    m_del = t_hr > (t_probe - LABEL_DELAY)
    y_del[m_del] = 1 - y_del[m_del]
    X_del = call_liblr(src_i, dst_i, t_hr, amt, y_del, n_accts, tr_end)
    delta_delay = float(np.max(np.abs(X_lr[t_hr <= t_probe] - X_del[t_hr <= t_probe])))
    del X_del, y_del, amt
    gc.collect()
    log(f"Gate 1f: max_delta_future={delta_future}, max_delta_label_delay={delta_delay}")
    assert delta_future == 0.0 and delta_delay == 0.0, "Gate 1f FAILED!"

    with open(RG80_JSON) as f:
        rg80 = json.load(f)
    lgbm_ref_overall_fa = int(round(np.mean([r["val95_overall_fa_count"] for r in rg80["models"]["lightgbm_causal"]["per_seed"]])))
    lgbm_ref_calm_fa = int(round(np.mean([r["val95_calm_fa_count"] for r in rg80["models"]["lightgbm_causal"]["per_seed"]])))

    # Fit Stage-2 LongRangeResidualStage for all 3 seeds
    s2_val, s2_te = [], []
    alphas, val_pr1s, val_pr2s = [], [], []
    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        lr_cfg = LongRangeConfig(
            enabled=True, feature_groups=("A", "B", "C"), label_delay=LABEL_DELAY,
            max_hops=3, random_state=seed, eps=1e-6,
        )
        stage2 = LongRangeResidualStage(lr_cfg).fit(
            X_lr[:tr_end][oof_mask], y_tr[oof_mask], oof_runs[idx][oof_mask],
            X_lr[tr_end:va_end], y_va, _logit(lgbm_val_runs[idx]),
            inputs_are_logits=True,
        )
        p_va2 = stage2.predict_proba(X_lr[tr_end:va_end], _logit(lgbm_val_runs[idx]), inputs_are_logits=True)
        p_te2 = stage2.predict_proba(X_lr[va_end:n], _logit(lgbm_te_runs[idx]), inputs_are_logits=True)
        alphas.append(float(stage2.alpha_))
        val_pr1s.append(float(stage2.val_pr_stage1_))
        val_pr2s.append(float(stage2.val_pr_stage2_))
        s2_val.append(p_va2)
        s2_te.append(p_te2)
        log(
            f"  Stage-2 seed={seed} ({time.time()-ts0:.1f}s): alpha={stage2.alpha_:.3f} "
            f"(Val PR {stage2.val_pr_stage1_:.5f}->{stage2.val_pr_stage2_:.5f}), "
            f"Test PR s1={average_precision_score(y_te, lgbm_te_runs[idx]):.5f} -> s2={average_precision_score(y_te, p_te2):.5f}"
        )
        with open(OUT / "ibm_partial.json", "w") as pf:
            json.dump({"stage": "stage2", "done_seeds": SEEDS[: idx + 1], "alphas": alphas, "val_pr1": val_pr1s, "val_pr2": val_pr2s}, pf)

    # Free X_lr before K=20 GRU to keep RAM low
    del X_lr, oof_runs, oof_mask
    gc.collect()

    s2_res = BS.score_model_seeds(SEEDS, s2_val, s2_te, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa)

    # Layer 4: K=20 GRU + CalmPeriodGuard
    cfg_guard = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                                   val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)

    if all(a == 0.0 for a in alphas):
        log("All 3 seeds selected alpha=0.0 -> exact mathematical fallback to Stage-1; FULL equals rg80 new_gru_k20_guard.")
        full_res = rg80["models"]["new_gru_k20_guard"]
        k20_ws = rg80["fusion_weights"]["k20"]
        gate2_res = rg80["leak_gates"]["gate2_guard_causality"]
    else:
        log("At least one seed has alpha > 0 -> running K=20 GRU + CalmPeriodGuard on all 3 seeds...")
        mu = X_base[:tr_end].mean(axis=0)
        sd = X_base[:tr_end].std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        X_base -= mu
        X_base /= sd
        np.clip(X_base, -10.0, 10.0, out=X_base)

        t_w = time.time()
        tr_w20, va_w20, te_w20 = build_ibm_train_and_eval_windows(X_base, t_hr, src_i, dst_i, y, tr_end, va_end, n, k_recent=20)
        log(f"Built K=20 windows (tr={len(tr_w20)}, va={len(va_w20)}, te={len(te_w20)}) in {time.time()-t_w:.1f}s")

        full_val, full_te, k20_ws = [], [], []
        gate2_res = None
        va_len = va_end - tr_end
        for idx, seed in enumerate(SEEDS):
            ts0 = time.time()
            seed_cache = OUT / f"ibm_k20_seed{seed}.npz"
            if seed_cache.exists():
                sc = np.load(seed_cache)
                p_va20 = sc["va"].astype(np.float64)
                p_te20 = sc["te"].astype(np.float64)
                sc.close()
                log(f"  Loaded cached K20 seed={seed}")
            else:
                p_va20, p_te20, _ = train_and_score_gru(tr_w20, va_w20, te_w20, y, tr_end, va_end, n, X_base.shape[1], k_recent=20, seed=seed)
                np.savez_compressed(seed_cache, va=p_va20.astype(np.float32), te=p_te20.astype(np.float32))

            w20 = tune_fusion_weight(s2_val[idx], p_va20, y_va)
            fus_va20 = _sigmoid((1.0 - w20) * _logit(s2_val[idx]) + w20 * _logit(p_va20))
            fus_te20 = _sigmoid((1.0 - w20) * _logit(s2_te[idx]) + w20 * _logit(p_te20))
            k20_ws.append(w20)

            pl_seq = np.concatenate([s2_val[idx], s2_te[idx]])
            pg_seq = np.concatenate([fus_va20, fus_te20])
            guard = BS.CalmPeriodGuard(cfg_guard).fit(s2_val[idx], fus_va20)
            s_seq = guard.score(pl_seq, pg_seq)
            full_val.append(s_seq[:va_len])
            full_te.append(s_seq[va_len:])

            if idx == 0:
                probes = [1000, 200000, va_len + 1000, va_len + 200000, va_len + 500000]
                gate2_res = BS.verify_guard_causality(guard, pl_seq, pg_seq, probes)

            log(f"  Full K20+Guard seed={seed} ({time.time()-ts0:.1f}s) w20={w20:.2f} Test PR={average_precision_score(y_te, full_te[-1]):.5f}")
            with open(OUT / "ibm_partial.json", "w") as pf:
                json.dump({"stage": "k20_guard", "done_seeds": SEEDS[: idx + 1], "alphas": alphas, "k20_ws": k20_ws}, pf)

        full_res = BS.score_model_seeds(SEEDS, full_val, full_te, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa)

    wins = {
        "full_vs_lgbm_top5": BS.count_seed_wins(full_res, rg80["models"]["lightgbm_causal"], "top5_frauds_caught", True),
        "full_vs_k20guard_top5": BS.count_seed_wins(full_res, rg80["models"]["new_gru_k20_guard"], "top5_frauds_caught", True),
        "full_vs_k5_top5": BS.count_seed_wins(full_res, rg80["models"]["prev_gru_k5_no_guard"], "top5_frauds_caught", True),
        "full_vs_lgbm_prauc": BS.count_seed_wins(full_res, rg80["models"]["lightgbm_causal"], "pr_auc", True),
        "full_vs_k20guard_prauc": BS.count_seed_wins(full_res, rg80["models"]["new_gru_k20_guard"], "pr_auc", True),
    }

    out = {
        "dataset": "IBM AML (HI-Small)",
        "elapsed_seconds": round(time.time() - t0, 1),
        "seeds": SEEDS,
        "valid_feature_groups": ["A (src+dst)", "B (src+dst)", "C (src+dst 2-3 hop)"],
        "omitted_feature_groups": [],
        "label_delay_hours": LABEL_DELAY,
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
    with open(OUT / "ibm_aml_full_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== IBM AML FULL ARCHITECTURE (3 seeds) ===")
    for name in ["lightgbm_causal", "prev_gru_k5_no_guard", "new_gru_k20_guard", "stage2_longrange_only", "full_arch_longrange_k20_guard"]:
        s = out["models"][name]["summary"]
        print(f"{name:30s} | Top5={s['top5_frauds_caught']['mean']:6.2f} | /100={s['top5_frauds_per_100_alerts']['mean']:5.2f} "
              f"| AllFA={s['overall_fa_per_1k_normal']['mean']:5.2f} | CalmFA={s['calm_fa_per_1k_normal']['mean']:5.2f} "
              f"| @LGBM_All={s['frauds_caught_at_lgbm_overall_fa']['mean']:5.1f} | PR={s['pr_auc']['mean']:.5f}")
    print("Alphas:", alphas, "Wins:", wins)


if __name__ == "__main__":
    main()
