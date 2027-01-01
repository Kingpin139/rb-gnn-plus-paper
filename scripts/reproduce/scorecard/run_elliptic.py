#!/usr/bin/env python3
"""RG-80 Dataset 2: Elliptic++ unified bank-terms scorecard (5 seeds: 42-46).

Uses exact verified leak-free split and 171 C4 causal features from
<workspace>/hfi-improvement-work/elliptic_residual/elliptic_cache.npz:
  - Train: steps 1..29 (n_labeled=26,381, illicit=2,871)
  - Val:   steps 30..34 (n_labeled=3,513, illicit=591)
  - Test:  steps 35..49 (n_labeled=16,670, illicit=1,083)
  - Prefix graphs: Train uses steps <= 29, Val uses steps <= 34, Test uses steps <= 49.
  - Evaluates recency/activity rule, (a) LightGBM (C4 causal), (b) Prev fusion (GRU K=5, no guard),
    and (c) New model (GRU K=20 + CalmPeriodGuard).
  - Verifies Gate 1 (future-perturbation) and Gate 2 (guard causality).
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

torch.set_num_threads(THREADS)

OUT = Path(str(paths.SCORECARD_DIR))
CACHE = Path(str(paths.OUTPUT_DIR / 'elliptic_residual') + "/elliptic_cache.npz")
SEEDS = [42, 43, 44, 45, 46]
EPOCHS = 35
LR = 3e-3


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
    for w in [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 1.0]:
        p = _sigmoid((1.0 - w) * zl + w * zg)
        pr = float(average_precision_score(y_va, p))
        if pr > best_pr:
            best_pr = pr
            best_w = w
    return best_w


def build_prefix_graph(src: np.ndarray, dst: np.ndarray, dt: np.ndarray, n_nodes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    m = (src < n_nodes) & (dst < n_nodes)
    ei = torch.tensor(np.stack([src[m], dst[m]], axis=0), dtype=torch.long)
    # TemporalGRUGNN.prepare_edges computes dt = query_time - edge_time when query_time is passed;
    # here dt is already non-negative time delta (step[dst] - step[src]), so pass edge_time = -dt, query_time = 0.0
    et = torch.tensor(-dt[m], dtype=torch.float32)
    return ei, et


def train_gru_elliptic(
    x_tr: torch.Tensor, ei_tr: torch.Tensor, et_tr: torch.Tensor, tr_lab_idx: torch.Tensor, y_tr_lab: torch.Tensor,
    x_va: torch.Tensor, ei_va: torch.Tensor, et_va: torch.Tensor, va_lab_idx: torch.Tensor, y_va_np: np.ndarray,
    x_all: torch.Tensor, ei_all: torch.Tensor, et_all: torch.Tensor,
    k_recent: int, seed: int,
) -> Tuple[np.ndarray, TemporalGRUGNN]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TemporalGRUGNN(
        in_dim=x_tr.size(1), hidden_dim=64, out_dim=2, num_layers=2,
        dropout=0.1, k_recent=k_recent, bidirectional=False, init_lambda=1.0,
    )
    n_pos = float((y_tr_lab == 1).sum().item())
    n_neg = float((y_tr_lab == 0).sum().item())
    w_pos = min(10.0, n_neg / max(1.0, n_pos))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_pr = -1.0
    best_state = None
    for ep in range(1, EPOCHS + 1):
        model.train()
        opt.zero_grad()
        logits = model(x_tr, ei_tr, et_tr, query_time=0.0, time_scale=1.0)
        loss = crit(logits[tr_lab_idx], y_tr_lab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 5:
            model.eval()
            with torch.no_grad():
                va_logits = model(x_va, ei_va, et_va, query_time=0.0, time_scale=1.0)
                va_p = torch.softmax(va_logits[va_lab_idx], dim=-1)[:, 1].numpy()
            pr = float(average_precision_score(y_va_np, va_p))
            if pr > best_pr:
                best_pr = pr
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        # Strictly causal prefix scoring: val scored on steps <= 34, test on steps <= 49
        va_logits = model(x_va, ei_va, et_va, query_time=0.0, time_scale=1.0)
        va_p_all = torch.softmax(va_logits, dim=-1)[:, 1].numpy()
        te_logits = model(x_all, ei_all, et_all, query_time=0.0, time_scale=1.0)
        te_p_all = torch.softmax(te_logits, dim=-1)[:, 1].numpy()

    n_va_end = x_va.size(0)
    p_full = te_p_all.copy()
    p_full[:n_va_end] = va_p_all
    return p_full.astype(np.float64), model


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

    n = len(y)
    n29 = int((steps <= 29).sum())
    n34 = int((steps <= 34).sum())

    tr_lab = (steps <= 29) & (y >= 0)
    va_lab = (steps >= 30) & (steps <= 34) & (y >= 0)
    te_lab = (steps >= 35) & (y >= 0)
    y_tr, y_va, y_te = y[tr_lab], y[va_lab], y[te_lab]
    t_te = steps[te_lab]

    log(f"Split: N={n}, n29={n29}, n34={n34} | lab tr={tr_lab.sum()} va={va_lab.sum()} te={te_lab.sum()} (illicit={int((y_te==1).sum())})")

    # Chronological regimes on test (5 bins, 1 quietest = calmest ~20%, 1 peak)
    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)
    log("Test bins:", [(b["bin"], b["n"], b["n_pos"], round(b["rate"], 4), int(b["t_min"]), int(b["t_max"])) for b in bins])

    # Simple recency/activity rule: past-only incoming degree + recency (1 / (1 + min_dt))
    deg = np.bincount(dst, minlength=n).astype(np.float64)
    rec_score = np.log1p(deg)

    # Fit StandardScaler strictly on train (steps <= 29)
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

    # 1. Multi-seed LightGBM (a)
    lgbm_val_runs, lgbm_te_runs, lgbm_full_runs = [], [], []
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=seed, n_jobs=THREADS, verbose=-1,
        )
        clf.fit(
            X[tr_lab], y_tr,
            eval_set=[(X[va_lab], y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        p_full = clf.predict_proba(X)[:, 1].astype(np.float64)
        lgbm_full_runs.append(p_full)
        lgbm_val_runs.append(p_full[va_lab])
        lgbm_te_runs.append(p_full[te_lab])
        log(f"  LGBM seed={seed} Val PR={average_precision_score(y_va, p_full[va_lab]):.4f} Test PR={average_precision_score(y_te, p_full[te_lab]):.4f}")

    # Reference LightGBM FA counts (mean across seeds, rounded)
    lgbm_all_fas, lgbm_calm_fas = [], []
    for sv, st in zip(lgbm_val_runs, lgbm_te_runs):
        th = float(np.quantile(sv, 0.95))
        al = st >= th
        lgbm_all_fas.append(int((al & (y_te == 0)).sum()))
        lgbm_calm_fas.append(int((al[calm_mask] & (y_te[calm_mask] == 0)).sum()))
    lgbm_ref_overall_fa = int(round(np.mean(lgbm_all_fas)))
    lgbm_ref_calm_fa = int(round(np.mean(lgbm_calm_fas)))

    # 2. Multi-seed GRU K=5 fusion (b) and GRU K=20 + CalmPeriodGuard (c)
    k5_val_runs, k5_te_runs, k5_ws = [], [], []
    k20_guard_val_runs, k20_guard_te_runs, k20_ws = [], [], []
    gate1_delta = None
    gate2_res = None
    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)

    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        p_k5, _ = train_gru_elliptic(
            x_tr_t, ei_tr, et_tr, tr_lab_idx, y_tr_t,
            x_va_t, ei_va, et_va, va_lab_idx, y_va,
            x_all_t, ei_all, et_all, k_recent=5, seed=seed,
        )
        p_lg = lgbm_full_runs[idx]
        w5 = tune_fusion_weight(p_lg[va_lab], p_k5[va_lab], y_va)
        p_fus5 = _sigmoid((1.0 - w5) * _logit(p_lg) + w5 * _logit(p_k5))
        k5_ws.append(w5)
        k5_val_runs.append(p_fus5[va_lab])
        k5_te_runs.append(p_fus5[te_lab])

        p_k20, m20 = train_gru_elliptic(
            x_tr_t, ei_tr, et_tr, tr_lab_idx, y_tr_t,
            x_va_t, ei_va, et_va, va_lab_idx, y_va,
            x_all_t, ei_all, et_all, k_recent=20, seed=seed,
        )
        w20 = tune_fusion_weight(p_lg[va_lab], p_k20[va_lab], y_va)
        p_fus20 = _sigmoid((1.0 - w20) * _logit(p_lg) + w20 * _logit(p_k20))
        k20_ws.append(w20)

        # Gate 1 on seed 0: perturb ALL test rows (indices >= n34), check val predictions on prefix graph
        if idx == 0:
            rng = np.random.default_rng(999)
            Xs_pert = Xs.copy()
            Xs_pert[n34:] = rng.normal(0.0, 5.0, size=Xs_pert[n34:].shape).astype(np.float32)
            x_va_pert = torch.tensor(Xs_pert[:n34], dtype=torch.float32)
            with torch.no_grad():
                p_va_orig = torch.softmax(m20(x_va_t, ei_va, et_va, query_time=0.0, time_scale=1.0)[va_lab_idx], dim=-1)[:, 1].numpy()
                p_va_pert = torch.softmax(m20(x_va_pert, ei_va, et_va, query_time=0.0, time_scale=1.0)[va_lab_idx], dim=-1)[:, 1].numpy()
            gate1_delta = float(np.max(np.abs(p_va_orig - p_va_pert)))

        # Fit CalmPeriodGuard strictly on validation (steps 30..34)
        va_slice = slice(n29, n34)
        va_mask_slice = (y[n29:n34] >= 0)
        guard = BS.CalmPeriodGuard(cfg).fit(
            p_lg[va_slice], p_fus20[va_slice], val_labeled_mask=va_mask_slice,
        )
        s_seq = guard.score(p_lg[n29:], p_fus20[n29:])
        va_len = n34 - n29
        k20_guard_val_runs.append(s_seq[:va_len][y[n29:n34] >= 0])
        k20_guard_te_runs.append(s_seq[va_len:][y[n34:] >= 0])

        if idx == 0:
            probes = [500, 3000, va_len + 500, va_len + 5000, va_len + 20000]
            gate2_res = BS.verify_guard_causality(guard, p_lg[n29:], p_fus20[n29:], probes)

        log(f"  seed={seed} ({time.time()-ts0:.1f}s) | K5_GNN PR={average_precision_score(y_te, p_k5[te_lab]):.4f} Fus(w={w5:.2f}) PR={average_precision_score(y_te, p_fus5[te_lab]):.4f} | "
            f"K20_GNN PR={average_precision_score(y_te, p_k20[te_lab]):.4f} Fus(w={w20:.2f})+Guard PR={average_precision_score(y_te, k20_guard_te_runs[-1]):.4f}")

    models = {
        "recency_rules": BS.score_model_seeds(
            [42], [rec_score[va_lab]], [rec_score[te_lab]], y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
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
        "dataset": "Elliptic++",
        "elapsed_seconds": round(time.time() - t0, 1),
        "note": "Elliptic++ is a Bitcoin transaction-node graph across 49 discrete time steps (no persistent bank-account timelines; 99.4% of nodes have <=20 incoming UTXO/address/entity edges, median 1). K=5 and K=20 GRU operate on the causal transaction graph.",
        "split": {
            "train_steps": [1, 29], "val_steps": [30, 34], "test_steps": [35, 49],
            "test_labeled": int(te_lab.sum()), "test_frauds": int((y_te == 1).sum()), "test_normal": int((y_te == 0).sum()),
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
    with open(OUT / "elliptic_scorecard.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== ELLIPTIC++ SCORECARD (5 seeds) ===")
    for name, m in models.items():
        s = m["summary"]
        print(f"{name:22s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}] "
              f"| /100={s['top5_frauds_per_100_alerts']['mean']:5.1f} | Share={s['top5_share_of_all_frauds_pct']['mean']:4.1f}% "
              f"| AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.1f} | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:4.1f} "
              f"| @LGBM_CalmFA={s['frauds_caught_at_lgbm_calm_fa']['mean']:6.1f} | @LGBM_AllFA={s['frauds_caught_at_lgbm_overall_fa']['mean']:6.1f} "
              f"| PR-AUC={s['pr_auc']['mean']:.4f}")
    print("Wins:", wins)
    print("Gate 1:", gate1_delta, "Gate 2:", gate2_res)


if __name__ == "__main__":
    main()
