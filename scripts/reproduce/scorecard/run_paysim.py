#!/usr/bin/env python3
"""RG-80 Dataset 3: PaySim unified bank-terms scorecard (3 seeds: 42, 43, 44).

Reuses exact verified leak-free split and 27 causal features from
<workspace>/hfi-improvement-work/paysim_residual/paysim_cache.npz:
  - Train: [0, 1951895) (3,643 frauds)
  - Val:   [1951895, 2362332) (560 frauds)
  - Test:  [2362332, 2770409) (408,077 rows, 4,010 frauds)
  - Compares: recency/rules (high-value transfer rule), (a) LightGBM (causal),
    (b) Prev fusion (GRU K=5, no guard), (c) New model (GRU K=20 + CalmPeriodGuard).
  - Verifies Leak Gate 1 (future-perturbation) and Gate 2 (guard causality).
  - Flags PaySim as trivially easy / saturated.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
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
    """Exact TemporalGRUGNN with vectorized _trim_k_recent; skips redundant re-trim when pretrimmed."""
    pretrimmed = True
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
    @staticmethod
    def _trim_k_recent(edge_index: torch.Tensor, dt: torch.Tensor, k_recent: int):
        # Edges are pre-trimmed once per window via _trim_k_recent_vec
        return edge_index, dt


OUT = Path(str(paths.SCORECARD_DIR))
CACHE = Path(str(paths.OUTPUT_DIR / 'paysim_residual') + "/paysim_cache.npz")
SEEDS = [42, 43, 44]
WIN = 80_000
EPOCHS = 5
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
    for w in [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 1.0]:
        p = _sigmoid((1.0 - w) * zl + w * zg)
        pr = float(average_precision_score(y_va, p))
        if pr > best_pr:
            best_pr = pr
            best_w = w
    return best_w


def build_paysim_windows(Xs: np.ndarray, step: np.ndarray, src: np.ndarray, dst: np.ndarray,
                         tr_end: int, va_end: int, n: int, k_recent: int):
    hist = CausalGraphHistory(k_recent=k_recent)
    wins = []
    for seg_name, a, b in [("train", 0, tr_end), ("val", tr_end, va_end), ("test", va_end, n)]:
        for s in range(a, b, WIN):
            e = min(b, s + WIN)
            xa, ei, dt, n_ctx = build_causal_event_graph(
                Xs[s:e], step[s:e], [src[s:e], dst[s:e]], k_recent=k_recent, history=hist, return_edge_dir=False
            )
            # Pre-trim once per window so epochs don't repeat sorting
            ei, dt = FastTemporalGRUGNN._trim_k_recent_vec(ei, dt, k_recent)
            wins.append((seg_name, xa, ei, dt, n_ctx, s, e))
    return wins


def train_and_score_gru(wins, y: np.ndarray, tr_end: int, va_end: int, n: int, in_dim: int, k_recent: int, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = FastTemporalGRUGNN(
        in_dim=in_dim, hidden_dim=64, out_dim=2, num_layers=2,
        dropout=0.1, k_recent=k_recent, bidirectional=False, init_lambda=1.0,
    )
    tr_wins = [w for w in wins if w[0] == "train"]
    va_wins = [w for w in wins if w[0] == "val"]

    n_pos = float((y[:tr_end] == 1).sum())
    n_neg = float((y[:tr_end] == 0).sum())
    w_pos = min(20.0, n_neg / max(1.0, n_pos))
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, w_pos], dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_pr, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        for _, xa, ei, dt, n_ctx, s, e in tr_wins:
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
            for _, xa, ei, dt, n_ctx, s, e in va_wins:
                logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
                va_preds[s - tr_end: e - tr_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
        pr = float(average_precision_score(y[tr_end:va_end], va_preds))
        if pr > best_pr:
            best_pr = pr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    p_full = np.zeros(n, dtype=np.float64)
    with torch.no_grad():
        for _, xa, ei, dt, n_ctx, s, e in wins:
            logits = model(xa, ei, -dt, query_time=0.0, time_scale=1.0)
            p_full[s:e] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
    return p_full, model


def main():
    t0 = time.time()
    log("Loading PaySim cache...")
    d = np.load(CACHE, allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(np.int32)
    step = d["step"].astype(np.float64)
    src = d["src"]
    dst = d["dst"]
    amt = d["amt"].astype(np.float64)
    tr_end = int(d["split"][0])
    va_len_cfg = int(d["split"][2])
    va_end = tr_end + va_len_cfg
    n = int(len(y))
    assert tr_end == 1951895 and va_end == 2362332 and n == 2770409, f"Unexpected split: {tr_end}, {va_end}, {n}"

    y_tr, y_va, y_te = y[:tr_end], y[tr_end:va_end], y[va_end:n]
    t_te = step[va_end:n]
    log(f"Split: tr={tr_end} ({y_tr.sum()} pos), va={va_end-tr_end} ({y_va.sum()} pos), te={n-va_end} ({y_te.sum()} pos)")

    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)
    log("Test bins:", [(b["bin"], b["n"], b["n_pos"], round(b["rate"], 4)) for b in bins])

    rec_score = np.log1p(np.maximum(amt, 0.0))

    mu = X[:tr_end].mean(axis=0)
    sd = X[:tr_end].std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xs = np.clip((X - mu) / sd, -10.0, 10.0).astype(np.float32)

    # 1. Multi-seed LightGBM (a)
    lgbm_val_runs, lgbm_te_runs, lgbm_full_runs = [], [], []
    for seed in SEEDS:
        clf = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=seed, n_jobs=THREADS, verbose=-1,
        )
        clf.fit(
            X[:tr_end], y_tr,
            eval_set=[(X[tr_end:va_end], y_va)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        p_full = clf.predict_proba(X)[:, 1].astype(np.float64)
        lgbm_full_runs.append(p_full)
        lgbm_val_runs.append(p_full[tr_end:va_end])
        lgbm_te_runs.append(p_full[va_end:n])
        log(f"  LGBM seed={seed} Val PR={average_precision_score(y_va, p_full[tr_end:va_end]):.5f} Test PR={average_precision_score(y_te, p_full[va_end:n]):.5f}")

    lgbm_all_fas, lgbm_calm_fas = [], []
    for sv, st in zip(lgbm_val_runs, lgbm_te_runs):
        th = float(np.quantile(sv, 0.95))
        al = st >= th
        lgbm_all_fas.append(int((al & (y_te == 0)).sum()))
        lgbm_calm_fas.append(int((al[calm_mask] & (y_te[calm_mask] == 0)).sum()))
    lgbm_ref_overall_fa = int(round(np.mean(lgbm_all_fas)))
    lgbm_ref_calm_fa = int(round(np.mean(lgbm_calm_fas)))

    # 2. K=5 GRU fusion (b)
    t_w = time.time()
    wins_k5 = build_paysim_windows(Xs, step, src, dst, tr_end, va_end, n, k_recent=5)
    log(f"Built {len(wins_k5)} K=5 windows in {time.time()-t_w:.1f}s (edges={sum(w[2].size(1) for w in wins_k5):,})")
    k5_val_runs, k5_te_runs, k5_ws = [], [], []
    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        p_k5, _ = train_and_score_gru(wins_k5, y, tr_end, va_end, n, Xs.shape[1], k_recent=5, seed=seed)
        p_lg = lgbm_full_runs[idx]
        w5 = tune_fusion_weight(p_lg[tr_end:va_end], p_k5[tr_end:va_end], y_va)
        p_fus5 = _sigmoid((1.0 - w5) * _logit(p_lg) + w5 * _logit(p_k5))
        k5_ws.append(w5)
        k5_val_runs.append(p_fus5[tr_end:va_end])
        k5_te_runs.append(p_fus5[va_end:n])
        with open(OUT / "paysim_partial.json", "w") as _pf: json.dump({"stage": "k5", "done_seeds": SEEDS[:idx+1], "k5_ws": k5_ws}, _pf)
        log(f"  K5 seed={seed} ({time.time()-ts0:.1f}s) GNN PR={average_precision_score(y_te, p_k5[va_end:n]):.5f} Fus(w={w5:.2f}) PR={average_precision_score(y_te, p_fus5[va_end:n]):.5f}")
    del wins_k5
    gc.collect()

    # 3. K=20 GRU + CalmPeriodGuard (c)
    t_w = time.time()
    wins_k20 = build_paysim_windows(Xs, step, src, dst, tr_end, va_end, n, k_recent=20)
    log(f"Built {len(wins_k20)} K=20 windows in {time.time()-t_w:.1f}s (edges={sum(w[2].size(1) for w in wins_k20):,})")
    k20_guard_val_runs, k20_guard_te_runs, k20_ws = [], [], []
    gate1_delta = None
    gate2_res = None
    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)

    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        p_k20, m20 = train_and_score_gru(wins_k20, y, tr_end, va_end, n, Xs.shape[1], k_recent=20, seed=seed)
        p_lg = lgbm_full_runs[idx]
        w20 = tune_fusion_weight(p_lg[tr_end:va_end], p_k20[tr_end:va_end], y_va)
        p_fus20 = _sigmoid((1.0 - w20) * _logit(p_lg) + w20 * _logit(p_k20))
        k20_ws.append(w20)

        if idx == 0:
            rng = np.random.default_rng(999)
            Xs_pert = Xs.copy()
            Xs_pert[va_end:] = rng.normal(0.0, 5.0, size=Xs_pert[va_end:].shape).astype(np.float32)
            wins_pert = build_paysim_windows(Xs_pert, step, src, dst, tr_end, va_end, n, k_recent=20)
            p_va_pert = np.zeros(va_end - tr_end, dtype=np.float64)
            with torch.no_grad():
                for seg, xa, ei, dt, n_ctx, s, e in wins_pert:
                    if seg == "val":
                        logits = m20(xa, ei, -dt, query_time=0.0, time_scale=1.0)
                        p_va_pert[s - tr_end: e - tr_end] = torch.softmax(logits[n_ctx:], dim=-1)[:, 1].numpy()
            gate1_delta = float(np.max(np.abs(p_k20[tr_end:va_end] - p_va_pert)))
            del Xs_pert, wins_pert
            gc.collect()

        guard = BS.CalmPeriodGuard(cfg).fit(p_lg[tr_end:va_end], p_fus20[tr_end:va_end])
        s_seq = guard.score(p_lg[tr_end:n], p_fus20[tr_end:n])
        va_len = va_end - tr_end
        k20_guard_val_runs.append(s_seq[:va_len])
        k20_guard_te_runs.append(s_seq[va_len:])

        if idx == 0:
            probes = [1000, 100000, va_len + 1000, va_len + 100000, va_len + 300000]
            gate2_res = BS.verify_guard_causality(guard, p_lg[tr_end:n], p_fus20[tr_end:n], probes)

        with open(OUT / "paysim_partial.json", "w") as _pf: json.dump({"stage": "k20", "done_seeds": SEEDS[:idx+1], "k20_ws": k20_ws, "gate1_delta": gate1_delta}, _pf)
        log(f"  K20 seed={seed} ({time.time()-ts0:.1f}s) GNN PR={average_precision_score(y_te, p_k20[va_end:n]):.5f} Fus(w={w20:.2f})+Guard PR={average_precision_score(y_te, k20_guard_te_runs[-1]):.5f}")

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
        "dataset": "PaySim",
        "elapsed_seconds": round(time.time() - t0, 1),
        "flag_suspicious": True,
        "flag_reason": "PaySim is a synthetic mobile-money simulator where fraud almost always drains the origin account balance to zero; tabular LightGBM alone already hits ~0.999+ PR-AUC and catches nearly 100% of frauds. Treat as a sanity check only, not proof of GNN advantage.",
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
    with open(OUT / "paysim_scorecard.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PAYSIM SCORECARD (3 seeds) ===")
    for name, m in models.items():
        s = m["summary"]
        print(f"{name:22s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}] "
              f"| /100={s['top5_frauds_per_100_alerts']['mean']:5.1f} | Share={s['top5_share_of_all_frauds_pct']['mean']:5.1f}% "
              f"| AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.1f} | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:5.1f} "
              f"| @LGBM_CalmFA={s['frauds_caught_at_lgbm_calm_fa']['mean']:6.1f} | @LGBM_AllFA={s['frauds_caught_at_lgbm_overall_fa']['mean']:6.1f} "
              f"| PR-AUC={s['pr_auc']['mean']:.5f}")
    print("Wins:", wins)
    print("Gate 1:", gate1_delta, "Gate 2:", gate2_res)


if __name__ == "__main__":
    main()
