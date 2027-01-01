#!/usr/bin/env python3
"""RG-80 Dataset 5: IEEE-CIS unified bank-terms scorecard (3 seeds: 42, 43, 44).

Reuses exact verified leak-free split and 30-day label-delay protocol from RG-76 / RG-79:
  - Train:   [0, 413378)
  - Val ES:  [413378, 457668)
  - Val Cal: [457668, 501959)  (fusion weight + CalmPeriodGuard fit strictly here)
  - Test:    [501959, 590540)  (88,581 rows, 3,083 frauds, 3.48%)
  - Reuses verified LightGBM (D_30d_no_v) and cached 3-seed GRU K=5 fusion from RG-79.
  - Trains 3 seeds (42, 43, 44) of GRU K=20 (TemporalGRUGNN_IEEE) and applies the repo's
    CalmPeriodGuard (smooth_lf_k20, commit 00c546c).
  - Verifies Leak Gate 1 (future-perturbation) and Gate 2 (guard causality).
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

os.environ["TORCH_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import numpy as np
import torch
from sklearn.metrics import average_precision_score

# Import IEEE-CIS helpers from RG-76 first (uses hfi-improvement-work's RBGNNPlus with causal_mode)
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.IEEE_K20_DIR))
import run_ieee_k20 as IK  # noqa: E402
import ieee_cis_residual_lib as L  # noqa: E402

# Now import bank_scorer (loads CalmPeriodGuard directly from commit 00c546c)
sys.path.append(str(paths.SCORECARD_DIR))
import bank_scorer as BS  # noqa: E402

torch.set_num_threads(8)

OUT = Path(str(paths.SCORECARD_DIR))
K5_CACHE = Path(str(paths.CALM_GUARD_OUT) + "/ieee_gru_k5_preds.npz")
K20_CACHE = OUT / "ieee_gru_k20_preds.npz"
SEEDS = [42, 43, 44]
EPOCHS = 8


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def main():
    t0 = time.time()
    log("Loading IEEE-CIS verified split, LightGBM baseline, and cached K=5 GRU predictions...")
    y_all = L.y.astype(np.int32)
    times = L.times.astype(np.float64)
    n = len(y_all)

    cal_mask = np.zeros(n, dtype=bool); cal_mask[L.CAL_S:L.CAL_E] = True
    te_mask = np.zeros(n, dtype=bool); te_mask[L.TE_S:L.TE_E] = True
    y_cal = y_all[cal_mask]
    y_te = y_all[te_mask]
    t_te = times[te_mask]

    p_lgbm = np.load(str(paths.IMPROVEMENT_RESULTS) + "/ieee_cis_gated_gnn_residual_preds.npz")["p_lgbm_full"].astype(np.float64)
    k5_npz = np.load(K5_CACHE)
    k5_fus_runs = [k5_npz["gru_k5_fus"][i].astype(np.float64) for i in range(3)]
    k5_gate1 = float(k5_npz["gate1_delta"])

    # Exact 10-bin chronological test split matching RG-79 (2 quietest bins = calmest 20%, peak bin = surge)
    calm_mask, peak_mask, bins = BS.make_chronological_regime_masks(y_te, t_te, n_bins=10, n_quiet_bins=2)
    log(f"Test n={len(y_te)}, frauds={int(y_te.sum())}, calm_normal={int((y_te[calm_mask]==0).sum())}")

    # Cheap recency/rules baseline: past-only entity activity count (card1 cumulative past tx count)
    ent0 = L.ENTS[0]
    counts: dict = {}
    rec_score = np.zeros(n, dtype=np.float64)
    for i in range(n):
        k = ent0[i]
        c = counts.get(k, 0)
        rec_score[i] = np.log1p(c)
        counts[k] = c + 1

    # Reference LightGBM FA counts at VAL_CAL 95th-percentile threshold
    th_lgbm = float(np.quantile(p_lgbm[cal_mask], 0.95))
    al_lgbm = p_lgbm[te_mask] >= th_lgbm
    lgbm_ref_overall_fa = int((al_lgbm & (y_te == 0)).sum())
    lgbm_ref_calm_fa = int((al_lgbm[calm_mask] & (y_te[calm_mask] == 0)).sum())

    # Train (or load) 3-seed K=20 GRU on IEEE-CIS
    if K20_CACHE.exists():
        log(f"Loading cached K=20 predictions from {K20_CACHE}")
        c20 = np.load(K20_CACHE)
        k20_gnn_runs = [c20["gru_k20_gnn"][i].astype(np.float64) for i in range(3)]
        k20_fus_runs = [c20["gru_k20_fus"][i].astype(np.float64) for i in range(3)]
        k20_ws = [float(w) for w in c20["weights"]]
        gate1_delta = float(c20["gate1_delta"])
    else:
        x_base = np.load(L.CACHE / "x_base_no_v.npy")
        x_fit = x_base[:L.TR_END]
        mean = np.nanmean(x_fit, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        std = np.nanstd(x_fit, axis=0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
        x_clean = np.where(np.isfinite(x_base), x_base, mean)
        x_std = np.clip((x_clean - mean) / std, -10.0, 10.0).astype(np.float32)
        del x_base, x_fit

        gate_state = torch.load(L.CKPT, map_location="cpu", weights_only=False)["gate_prior_state_dict"]
        log("Building IEEE-CIS causal windows for K=20...")
        tw = time.time()
        wins_k20 = IK.build_ieee_windows(x_std, L.ENTS, k_recent=20)
        log(f"Built {len(wins_k20)} K=20 windows in {time.time()-tw:.1f}s (edges={sum(w[1].size(1) for w in wins_k20):,})")

        k20_gnn_runs, k20_fus_runs, k20_ws = [], [], []
        gate1_delta = -1.0
        for idx, seed in enumerate(SEEDS):
            model, probs, info = IK.train_one_ieee(
                "gru", wins_k20, x_std.shape[1], gate_state, seed=seed, epochs=EPOCHS, tag=f"gru_k20_s{seed}"
            )
            w_f, p_fus = IK.calibrate_logit_fusion(p_lgbm, probs, y_cal, L.CAL_S, L.CAL_E)
            log(f"  gru_k20 s{seed}: GNN PR={average_precision_score(y_te, probs[te_mask]):.4f} | "
                f"Fusion(w={w_f:.2f}) PR={average_precision_score(y_te, p_fus[te_mask]):.4f} ({info['train_sec']:.1f}s)")
            if idx == 0:
                gate1_delta = float(IK.gate1_leak_check(model, "gru", x_std, 20, probs))
                log(f"  [gru_k20] Gate 1 future-perturbation Val max|Delta| = {gate1_delta:.3e}")
            k20_gnn_runs.append(probs)
            k20_fus_runs.append(p_fus)
            k20_ws.append(float(w_f))
            np.savez_compressed(
                OUT / f"ieee_gru_k20_seed{seed}.npz",
                gnn=probs.astype(np.float32), fus=p_fus.astype(np.float32),
                w=np.array(w_f, dtype=np.float64), gate1=np.array(gate1_delta, dtype=np.float64),
            )
            with open(OUT / "ieee_cis_partial.json", "w") as _pf:
                json.dump({"done_seeds": SEEDS[:idx+1], "k20_ws": k20_ws, "gate1_delta": gate1_delta}, _pf)

        np.savez_compressed(
            K20_CACHE,
            gru_k20_gnn=np.stack(k20_gnn_runs, axis=0).astype(np.float32),
            gru_k20_fus=np.stack(k20_fus_runs, axis=0).astype(np.float32),
            weights=np.array(k20_ws, dtype=np.float64),
            gate1_delta=np.array(gate1_delta, dtype=np.float64),
        )
        del wins_k20, x_clean, x_std
        gc.collect()

    # Apply repo's CalmPeriodGuard (smooth_lf_k20) fit strictly on VAL_CAL
    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)
    k20_guard_val_runs, k20_guard_te_runs = [], []
    gate2_res = None
    cal_len = L.CAL_E - L.CAL_S
    for idx, p_fus in enumerate(k20_fus_runs):
        guard = BS.CalmPeriodGuard(cfg).fit(p_lgbm[L.CAL_S:L.CAL_E], p_fus[L.CAL_S:L.CAL_E])
        s_seq = guard.score(p_lgbm[L.CAL_S:L.TE_E], p_fus[L.CAL_S:L.TE_E])
        k20_guard_val_runs.append(s_seq[:cal_len])
        k20_guard_te_runs.append(s_seq[cal_len:])
        if idx == 0:
            probes = [1000, 20000, cal_len + 1000, cal_len + 30000, cal_len + 70000]
            gate2_res = BS.verify_guard_causality(guard, p_lgbm[L.CAL_S:L.TE_E], p_fus[L.CAL_S:L.TE_E], probes)

    models = {
        "recency_rules": BS.score_model_seeds(
            [42], [rec_score[cal_mask]], [rec_score[te_mask]], y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
        "lightgbm_causal": BS.score_model_seeds(
            [42], [p_lgbm[cal_mask]], [p_lgbm[te_mask]], y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
        "prev_gru_k5_no_guard": BS.score_model_seeds(
            SEEDS, [p[cal_mask] for p in k5_fus_runs], [p[te_mask] for p in k5_fus_runs],
            y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
        ),
        "new_gru_k20_guard": BS.score_model_seeds(
            SEEDS, k20_guard_val_runs, k20_guard_te_runs,
            y_te, calm_mask, peak_mask, lgbm_ref_overall_fa, lgbm_ref_calm_fa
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
        "dataset": "IEEE-CIS",
        "elapsed_seconds": round(time.time() - t0, 1),
        "protocol": "30-day label delay, 283 no_v causal features, VAL_CAL-calibrated fusion + CalmPeriodGuard",
        "split": {
            "train": [0, L.TR_END], "val_es": [L.ES_S, L.ES_E], "val_cal": [L.CAL_S, L.CAL_E], "test": [L.TE_S, L.TE_E],
            "test_labeled": int(len(y_te)), "test_frauds": int(y_te.sum()), "test_normal": int((y_te == 0).sum()),
            "test_bins": bins, "calm_normal": int((y_te[calm_mask] == 0).sum()),
        },
        "fusion_weights": {"k20": k20_ws},
        "leak_gates": {
            "gate1_k5_future_perturbation": {"pass": bool(k5_gate1 == 0.0), "max_abs_delta": k5_gate1},
            "gate1_k20_future_perturbation": {"pass": bool(gate1_delta == 0.0), "max_abs_delta": gate1_delta},
            "gate2_guard_causality": gate2_res,
        },
        "models": models,
        "seed_wins": wins,
    }
    with open(OUT / "ieee_cis_scorecard.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== IEEE-CIS SCORECARD (3 seeds) ===")
    for name, m in models.items():
        s = m["summary"]
        print(f"{name:22s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}] "
              f"| /100={s['top5_frauds_per_100_alerts']['mean']:5.2f} | Share={s['top5_share_of_all_frauds_pct']['mean']:5.1f}% "
              f"| AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.1f} | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:5.1f} "
              f"| @LGBM_CalmFA={s['frauds_caught_at_lgbm_calm_fa']['mean']:6.1f} | @LGBM_AllFA={s['frauds_caught_at_lgbm_overall_fa']['mean']:6.1f} "
              f"| PR-AUC={s['pr_auc']['mean']:.4f}")
    print("Wins:", wins)
    print("Gate 1 (K20):", gate1_delta, "Gate 2:", gate2_res)


if __name__ == "__main__":
    main()
