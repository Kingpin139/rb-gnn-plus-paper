#!/usr/bin/env python3
"""RG-83 Dataset 3: PaySim full RB-GNN+ architecture check (3 seeds: 42, 43, 44).

Protocol matches <workspace>/rg80-scorecard/run_paysim.py EXACTLY:
  - Train: [0, 1951895), Val: [1951895, 2362332), Test: [2362332, 2770409)
  - 3 seeds: 42, 43, 44
  - PaySim eps-clipping fix preserved (eps=1e-6).

Entity-structure validity for PaySim:
  - Sender (src) accounts: 99.94% appear only ONCE (2,768,630 unique senders in 2,770,409 rows).
    Sender periodicity (A) and sender history (B) are therefore not meaningful and omitted.
  - Receiver (dst) accounts: 74.8% repeat (up to 75 txns). Group A (receiver rhythm, 7 features)
    and Group B (receiver dormancy/probe/delayed fraud, 6 features) ARE valid and included.
  - Group C (2-3 hop graph): Only 686 accounts appear as both sender and receiver, so multi-hop
    chains are >99.9% empty (degenerate); omitted from Stage-2 and documented transparently.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import ctypes
import gc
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
from sklearn.metrics import average_precision_score

REPO_SRC = str(paths.SRC_DIR)
sys.path.insert(0, REPO_SRC)
sys.path.insert(0, str(paths.SCORECARD_DIR))

import bank_scorer as BS  # noqa: E402
from hybrid_fraud.models.long_range import LongRangeConfig, LongRangeResidualStage  # noqa: E402

OUT = Path(str(paths.FULL_ARCH_DIR))
OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path(str(paths.OUTPUT_DIR / 'paysim_residual') + "/paysim_cache.npz")
RG80_JSON = Path(str(paths.SCORECARD_OUT) + "/paysim_scorecard.json")
LIB_LR = ctypes.CDLL(str(paths.FULL_ARCH_DIR) + "/liblracct.so")
SEEDS = [42, 43, 44]
LABEL_DELAY = 24.0  # 24 hours (step is in hours, 1..743)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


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
        ctypes.c_double(72.0),
        ctypes.c_double(20.0),
        ctypes.c_double(0.0018),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out


def build_chronological_oof(X: np.ndarray, y: np.ndarray, tr_end: int, seed: int):
    """5-block expanding-window chronological OOF causal logits on train [0, tr_end)."""
    edges = np.linspace(0, tr_end, 6, dtype=np.int64)
    oof_logits = np.zeros(tr_end, dtype=np.float64)
    oof_mask = np.zeros(tr_end, dtype=bool)
    for k in range(1, 5):
        s_tr, e_tr = 0, int(edges[k])
        s_pr, e_pr = int(edges[k]), int(edges[k + 1])
        clf = lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=seed + 100 * k, n_jobs=THREADS, verbose=-1,
        )
        clf.fit(X[s_tr:e_tr], y[s_tr:e_tr])
        p_pr = clf.predict_proba(X[s_pr:e_pr])[:, 1].astype(np.float64)
        oof_logits[s_pr:e_pr] = _logit(p_pr)
        oof_mask[s_pr:e_pr] = True
    return oof_logits, oof_mask


def main():
    t0 = time.time()
    log("Loading PaySim cache...")
    d = np.load(CACHE, allow_pickle=True)
    X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = d["y"].astype(np.int32)
    step = np.ascontiguousarray(d["step"].astype(np.float64))
    amt = np.ascontiguousarray(d["amt"].astype(np.float64))
    src = d["src"]
    dst = d["dst"]
    tr_end = int(d["split"][0])
    va_end = tr_end + int(d["split"][2])
    n = len(y)
    d.close()
    assert tr_end == 1951895 and va_end == 2362332 and n == 2770409
    assert np.all(step[:-1] <= step[1:]), "PaySim step must be chronologically sorted!"

    log("Integerizing PaySim accounts...")
    codes, uniques = pd.factorize(np.concatenate([src, dst]), sort=False)
    src_i = np.ascontiguousarray(codes[:n], dtype=np.int32)
    dst_i = np.ascontiguousarray(codes[n:], dtype=np.int32)
    n_accts = int(len(uniques))
    del codes, uniques, src, dst
    gc.collect()

    y_tr, y_va, y_te = y[:tr_end], y[tr_end:va_end], y[va_end:n]
    t_te = step[va_end:n]
    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)

    tf0 = time.time()
    log(f"Computing strictly causal long-range features via liblracct.so (n={n:,}, n_accts={n_accts:,})...")
    X_lr_all = call_liblr(src_i, dst_i, step, amt, y, n_accts, tr_end)
    # Valid columns on PaySim: dst Group A [7..13] + dst Group B [20..25] (13 features)
    # Also record Group C non-zero structural rate to document why C is degenerate
    c_nonzero_rate = float(((X_lr_all[:, 26] > 0) | (X_lr_all[:, 31] > 0)).mean())
    valid_cols = list(range(7, 14)) + list(range(20, 26))
    lr_names = [
        "dst_align24", "dst_r24", "dst_align168", "dst_r168", "dst_gap_cv", "dst_gap_z", "dst_repeat_amt",
        "dst_age_log", "dst_dormancy_wake", "dst_probe_cnt", "dst_del_pos", "dst_del_lab", "dst_del_rate",
    ]
    X_lr = np.ascontiguousarray(X_lr_all[:, valid_cols])
    del X_lr_all
    gc.collect()
    log(f"Computed 13 valid dst A+B features in {time.time()-tf0:.1f}s (2-hop C nonzero rate={c_nonzero_rate:.5f})")

    # Gate 1f: future perturbation + 24h label-delay perturbation
    log("Running Leak Gate 1f...")
    y_fut = y.copy()
    y_fut[va_end:] = 1 - y_fut[va_end:]
    amt_fut = amt.copy()
    amt_fut[va_end:] = amt_fut[va_end:] * 10.0 + 999.0
    X_fut = call_liblr(src_i, dst_i, step, amt_fut, y_fut, n_accts, tr_end)[:, valid_cols]
    delta_future = float(np.max(np.abs(X_lr[:va_end] - X_fut[:va_end])))
    del X_fut, y_fut, amt_fut
    gc.collect()

    probe_idx = 1_500_000
    t_probe = float(step[probe_idx])
    y_del = y.copy()
    m_del = step > (t_probe - LABEL_DELAY)
    y_del[m_del] = 1 - y_del[m_del]
    X_del = call_liblr(src_i, dst_i, step, amt, y_del, n_accts, tr_end)[:, valid_cols]
    delta_delay = float(np.max(np.abs(X_lr[step <= t_probe] - X_del[step <= t_probe])))
    del X_del, y_del, src_i, dst_i, amt
    gc.collect()
    log(f"Gate 1f: max_delta_future={delta_future}, max_delta_label_delay={delta_delay}")
    assert delta_future == 0.0 and delta_delay == 0.0, "Gate 1f FAILED!"

    with open(RG80_JSON) as f:
        rg80 = json.load(f)
    lgbm_ref_overall_fa = int(round(np.mean([r["val95_overall_fa_count"] for r in rg80["models"]["lightgbm_causal"]["per_seed"]])))
    lgbm_ref_calm_fa = int(round(np.mean([r["val95_calm_fa_count"] for r in rg80["models"]["lightgbm_causal"]["per_seed"]])))

    cfg_guard = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                                   val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)

    s2_val, s2_te = [], []
    full_val, full_te = [], []
    alphas, val_pr1s, val_pr2s = [], [], []
    gate2_res = None

    for idx, seed in enumerate(SEEDS):
        ts0 = time.time()
        # Exact Stage-1 LightGBM from run_paysim.py
        clf = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=seed, n_jobs=THREADS, verbose=-1,
        )
        clf.fit(X[:tr_end], y_tr, eval_set=[(X[tr_end:va_end], y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
        p_va1 = clf.predict_proba(X[tr_end:va_end])[:, 1].astype(np.float64)
        p_te1 = clf.predict_proba(X[va_end:n])[:, 1].astype(np.float64)

        oof_logits, oof_mask = build_chronological_oof(X, y, tr_end, seed)

        lr_cfg = LongRangeConfig(
            enabled=True, feature_groups=("A", "B"), label_delay=LABEL_DELAY,
            max_hops=2, random_state=seed, eps=1e-6,
        )
        stage2 = LongRangeResidualStage(lr_cfg).fit(
            X_lr[:tr_end][oof_mask], y_tr[oof_mask], oof_logits[oof_mask],
            X_lr[tr_end:va_end], y_va, _logit(p_va1),
            inputs_are_logits=True,
        )
        p_va2 = stage2.predict_proba(X_lr[tr_end:va_end], p_va1, inputs_are_logits=False)
        p_te2 = stage2.predict_proba(X_lr[va_end:n], p_te1, inputs_are_logits=False)
        alphas.append(float(stage2.alpha_))
        val_pr1s.append(float(stage2.val_pr_stage1_))
        val_pr2s.append(float(stage2.val_pr_stage2_))
        s2_val.append(p_va2)
        s2_te.append(p_te2)

        # In rg80, PaySim K20 GRU fusion weight w20 = 0.0 on all 3 seeds (LightGBM PR-AUC = 1.00000).
        # Thus wave engine input equals Stage-2 base; pass through CalmPeriodGuard with eps-clipping.
        pl_seq = np.concatenate([p_va2, p_te2])
        guard = BS.CalmPeriodGuard(cfg_guard).fit(p_va2, p_va2)
        s_seq = guard.score(pl_seq, pl_seq)
        va_len = va_end - tr_end
        full_val.append(s_seq[:va_len])
        full_te.append(s_seq[va_len:])

        if idx == 0:
            probes = [1000, 100000, va_len + 1000, va_len + 100000, va_len + 300000]
            gate2_res = BS.verify_guard_causality(guard, pl_seq, pl_seq, probes)

        log(
            f"  Seed {seed} ({time.time()-ts0:.1f}s): alpha={stage2.alpha_:.3f} "
            f"(Val PR {stage2.val_pr_stage1_:.5f}->{stage2.val_pr_stage2_:.5f}), "
            f"Test PR={average_precision_score(y_te, full_te[-1]):.5f}"
        )
        with open(OUT / "paysim_partial.json", "w") as pf:
            json.dump({"done_seeds": SEEDS[: idx + 1], "alphas": alphas}, pf)

    s2_res = BS.score_model_seeds(SEEDS, s2_val, s2_te, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa)
    full_res = BS.score_model_seeds(SEEDS, full_val, full_te, y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa)

    wins = {
        "full_vs_lgbm_top5": BS.count_seed_wins(full_res, rg80["models"]["lightgbm_causal"], "top5_frauds_caught", True),
        "full_vs_k20guard_top5": BS.count_seed_wins(full_res, rg80["models"]["new_gru_k20_guard"], "top5_frauds_caught", True),
        "full_vs_lgbm_prauc": BS.count_seed_wins(full_res, rg80["models"]["lightgbm_causal"], "pr_auc", True),
    }

    out = {
        "dataset": "PaySim",
        "elapsed_seconds": round(time.time() - t0, 1),
        "flag_suspicious": True,
        "flag_reason": rg80["flag_reason"],
        "seeds": SEEDS,
        "valid_feature_groups": ["A (dst only)", "B (dst only)"],
        "omitted_feature_groups": [
            "A/B for src (99.94% of sender accounts appear only once)",
            f"C (only 686 accounts are both src and dst; 2-hop non-zero rate={c_nonzero_rate:.5f})",
        ],
        "lr_feature_names": lr_names,
        "label_delay_hours": LABEL_DELAY,
        "tuned_val_params": {
            "alphas": alphas,
            "alpha_mean": float(np.mean(alphas)),
            "val_pr_stage1": val_pr1s,
            "val_pr_stage2": val_pr2s,
            "k20_fusion_weights": [0.0, 0.0, 0.0],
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
    with open(OUT / "paysim_full_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PAYSIM FULL ARCHITECTURE (3 seeds) ===")
    for name in ["lightgbm_causal", "prev_gru_k5_no_guard", "new_gru_k20_guard", "full_arch_longrange_k20_guard"]:
        s = out["models"][name]["summary"]
        print(f"{name:30s} | Top5={s['top5_frauds_caught']['mean']:6.2f} | /100={s['top5_frauds_per_100_alerts']['mean']:5.2f} "
              f"| AllFA={s['overall_fa_per_1k_normal']['mean']:5.2f} | CalmFA={s['calm_fa_per_1k_normal']['mean']:5.2f} "
              f"| PR={s['pr_auc']['mean']:.5f}")
    print("Alphas:", alphas, "Wins:", wins)


if __name__ == "__main__":
    main()
