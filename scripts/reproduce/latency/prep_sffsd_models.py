"""Prepare S-FFSD models for the latency benchmark (seed 42 recipe of rg82 run_sffsd_longrange.py).

Saves: sffsd_stage1_lgbm_seed42.txt, sffsd_stage2_lr_seed42.txt, sffsd_models_meta.json
(alpha, guard parameters). Also checks the retrained models reproduce the cached evaluation
predictions (p_lgbm reference, gru_k20 seed 42).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb

sys.path.insert(0, str(paths.SFFSD_LIB_DIR))
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.SCORECARD_DIR))
sys.path.insert(0, str(paths.LONGRANGE_DIR))
import run_sffsd_ablation as base
import bank_scorer as BS
import sffsd_longrange_features as LRF
import run_sffsd_longrange as R82

OUT = Path(str(paths.LATENCY_DIR))
seed = 42
df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time", kind="mergesort").reset_index(drop=True)
labels = df["Labels"].to_numpy(dtype=np.int64)
n = len(df); tr_end, va_end = 46728, 62304
tr_lab = (np.arange(n) < tr_end) & (labels < 2)
va_lab = (np.arange(n) >= tr_end) & (np.arange(n) < va_end) & (labels < 2)
y_va = labels[va_lab]
feat_df, tab_cols, causal_cols, _ = base.extract_sffsd_features(df, train_end_idx=tr_end)
X_causal = feat_df[tab_cols + causal_cols].to_numpy(dtype=np.float32)
X_lr, lr_names, groups, _ = LRF.compute_sffsd_longrange_features(df, train_end=tr_end, label_delay=1000.0)

bst_base = R82.train_lgbm_binary(X_causal[tr_lab], labels[tr_lab], X_causal[va_lab], y_va, seed=seed)
z_base = bst_base.predict(X_causal, num_iteration=bst_base.best_iteration, raw_score=True)
p_base = R82.sigmoid(z_base)
bst_base.save_model(str(OUT / "sffsd_stage1_lgbm_seed42.txt"), num_iteration=bst_base.best_iteration)
p_ref = np.load(str(paths.IMPROVEMENT_RESULTS) + "/sffsd_gated_gnn_residual_preds.npz")["p_lgbm"].astype(np.float64)
print("stage1 trees", bst_base.num_trees(), "best_iter", bst_base.best_iteration, "feats", X_causal.shape[1],
      "max|p_base - cached p_lgbm_ref|", float(np.max(np.abs(p_base - p_ref))))

oof_z, oof_mask = R82.build_chronological_oof_causal(X_causal, labels, tr_end, seed=seed)
X_s2_tr = np.column_stack([X_lr[oof_mask], oof_z[oof_mask]]).astype(np.float32)
X_s2_va = np.column_stack([X_lr[va_lab], z_base[va_lab]]).astype(np.float32)
X_s2_all = np.column_stack([X_lr, z_base]).astype(np.float32)
bst_s2 = R82.train_lgbm_binary(X_s2_tr, labels[oof_mask], X_s2_va, y_va, seed=seed + 500,
                              init_tr=oof_z[oof_mask], init_va=z_base[va_lab], lr=0.03, num_leaves=15)
delta = bst_s2.predict(X_s2_all, num_iteration=bst_s2.best_iteration, raw_score=True)
alpha, p_s2 = R82.tune_residual_alpha(z_base, delta, y_va, va_lab)
bst_s2.save_model(str(OUT / "sffsd_stage2_lr_seed42.txt"), num_iteration=bst_s2.best_iteration)
print("stage2 trees", bst_s2.num_trees(), "best_iter", bst_s2.best_iteration, "alpha", alpha)

pg = np.load(str(paths.TGRAB_RESULTS) + "/preds_sweep.npz")["gru_k20"][0].astype(np.float64)
cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                         val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)
guard = BS.CalmPeriodGuard(cfg).fit(p_s2[tr_end:va_end], pg[tr_end:va_end], val_labeled_mask=(labels[tr_end:va_end] < 2))
gd = guard.to_dict()
meta = {"seed": seed, "stage1_trees": bst_base.num_trees(), "stage1_best_iter": bst_base.best_iteration,
        "stage1_features": int(X_causal.shape[1]), "stage2_trees": bst_s2.num_trees(),
        "stage2_best_iter": bst_s2.best_iteration, "alpha": float(alpha), "guard": gd,
        "stage1_vs_cached_ref_maxdiff": float(np.max(np.abs(p_base - p_ref)))}
(OUT / "sffsd_models_meta.json").write_text(json.dumps(meta, indent=2, default=str))
np.savez(OUT / "sffsd_retrained_preds_seed42.npz", p_base=p_base, z_base=z_base, p_s2=p_s2)
print(json.dumps(gd, default=str)[:1500])
