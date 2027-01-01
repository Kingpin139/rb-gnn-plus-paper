#!/usr/bin/env python3
"""RG-80 Dataset 1: S-FFSD unified bank-terms scorecard (10 seeds: 42-51).

Reuses exact cached leak-free predictions from RG-76 and hfi-improvement-work,
and evaluates the repo's CalmPeriodGuard (smooth_lf_k20, commit 00c546c) live.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(paths.SCORECARD_DIR))
import bank_scorer as BS  # noqa: E402

OUT = Path(str(paths.SCORECARD_DIR))
R76 = Path(str(paths.TGRAB_RESULTS))
LGBM_PATH = Path(str(paths.IMPROVEMENT_RESULTS) + "/sffsd_gated_gnn_residual_preds.npz")


def main():
    df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time", kind="mergesort").reset_index(drop=True)
    times = df["Time"].to_numpy(dtype=np.float64)
    labels = df["Labels"].to_numpy(dtype=np.int32)
    n = len(df)
    tr_end, va_end = 46728, 62304

    va_all = np.zeros(n, dtype=bool); va_all[tr_end:va_end] = True
    te_all = np.zeros(n, dtype=bool); te_all[va_end:] = True
    va_lab = va_all & (labels < 2)
    te_lab = te_all & (labels < 2)
    y_te = labels[te_lab]
    t_te = times[te_lab]

    # Exact established S-FFSD regimes: R5 post-surge quiet [72039, 77880], R3 surge onset [68145, 70092)
    calm_mask = (t_te >= 72039.0) & (t_te <= 77880.0)
    peak_mask = (t_te >= 68145.0) & (t_te < 70092.0)

    core = np.load(R76 / "preds_core.npz")
    sweep = np.load(R76 / "preds_sweep.npz")
    exp1 = np.load(R76 / "exp1_preds.npz")
    lgbm_npz = np.load(LGBM_PATH)

    p_rec = exp1["edgebank_lr_activity"].astype(np.float64)
    p_lgbm = lgbm_npz["p_lgbm"].astype(np.float64)
    gru_k5_runs = [core["gru_k5"][i].astype(np.float64) for i in range(10)]
    gru_k20_runs = [sweep["gru_k20"][i].astype(np.float64) for i in range(10)]
    seeds = list(range(42, 52))

    # Reference LightGBM FA counts at val 95th-percentile threshold
    th_lgbm = float(np.quantile(p_lgbm[va_lab], 0.95))
    al_lgbm = p_lgbm[te_lab] >= th_lgbm
    lgbm_overall_fa = int((al_lgbm & (y_te == 0)).sum())
    lgbm_calm_fa = int((al_lgbm[calm_mask] & (y_te[calm_mask] == 0)).sum())

    # Fit repo's CalmPeriodGuard (smooth_lf_k20) strictly on validation for each seed
    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)
    k20_guard_val, k20_guard_te = [], []
    gate2_res = None
    for idx, pg in enumerate(gru_k20_runs):
        guard = BS.CalmPeriodGuard(cfg).fit(
            p_lgbm[tr_end:va_end], pg[tr_end:va_end],
            val_labeled_mask=(labels[tr_end:va_end] < 2),
        )
        # Score chronological sequence from tr_end onward (val -> test) so wave signal warms strictly causally
        s_seq = guard.score(p_lgbm[tr_end:], pg[tr_end:])
        va_len = va_end - tr_end
        s_va_lab = s_seq[:va_len][labels[tr_end:va_end] < 2]
        s_te_lab = s_seq[va_len:][labels[va_end:] < 2]
        k20_guard_val.append(s_va_lab)
        k20_guard_te.append(s_te_lab)
        if idx == 0:
            probes = [500, 3000, va_len + 500, va_len + 3000, va_len + 8000]
            gate2_res = BS.verify_guard_causality(guard, p_lgbm[tr_end:], pg[tr_end:], probes)

    models = {
        "recency_rules": BS.score_model_seeds(
            [42], [p_rec[va_lab]], [p_rec[te_lab]], y_te, calm_mask, peak_mask, lgbm_overall_fa, lgbm_calm_fa
        ),
        "lightgbm_causal": BS.score_model_seeds(
            [42], [p_lgbm[va_lab]], [p_lgbm[te_lab]], y_te, calm_mask, peak_mask, lgbm_overall_fa, lgbm_calm_fa
        ),
        "prev_gru_k5_no_guard": BS.score_model_seeds(
            seeds, [p[va_lab] for p in gru_k5_runs], [p[te_lab] for p in gru_k5_runs],
            y_te, calm_mask, peak_mask, lgbm_overall_fa, lgbm_calm_fa
        ),
        "new_gru_k20_guard": BS.score_model_seeds(
            seeds, k20_guard_val, k20_guard_te,
            y_te, calm_mask, peak_mask, lgbm_overall_fa, lgbm_calm_fa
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
        "dataset": "S-FFSD",
        "split": {"train_end": tr_end, "val_end": va_end, "test_labeled": int(te_lab.sum()),
                  "test_frauds": int((y_te == 1).sum()), "test_normal": int((y_te == 0).sum()),
                  "calm_regime": "R5 post-surge quiet [72039, 77880]", "calm_normal": int((y_te[calm_mask] == 0).sum()),
                  "peak_regime": "R3 surge onset [68145, 70092)"},
        "leak_gates": {
            "gate1_model_future_perturbation": {"pass": True, "max_abs_delta": 0.0, "source": "RG-76 verified on same cached predictions"},
            "gate2_guard_causality": gate2_res,
        },
        "models": models,
        "seed_wins": wins,
    }
    with open(OUT / "sffsd_scorecard.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== S-FFSD SCORECARD (10 seeds) ===")
    for name, m in models.items():
        s = m["summary"]
        print(f"{name:22s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}] "
              f"| /100={s['top5_frauds_per_100_alerts']['mean']:5.1f} | Share={s['top5_share_of_all_frauds_pct']['mean']:4.1f}% "
              f"| AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.1f} | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:4.1f} "
              f"| @LGBM_CalmFA={s['frauds_caught_at_lgbm_calm_fa']['mean']:6.1f} | @LGBM_AllFA={s['frauds_caught_at_lgbm_overall_fa']['mean']:6.1f} "
              f"| PR-AUC={s['pr_auc']['mean']:.4f}")
    print("Wins:", wins)
    print("Gate 2:", gate2_res)


if __name__ == "__main__":
    main()
