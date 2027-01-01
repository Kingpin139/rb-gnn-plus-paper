"""Prepare IEEE-CIS models for the latency benchmark (seed 42 recipe of rg82 run_ieee_longrange.py)."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json, sys, gc
from pathlib import Path
import numpy as np, lightgbm as lgb
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.IEEE_K20_DIR))
sys.path.insert(0, str(paths.LONGRANGE_DIR))
sys.path.append(str(paths.SCORECARD_DIR))
import ieee_cis_residual_lib as L
import bank_scorer as BS
import run_ieee_longrange as R

OUT = Path(str(paths.LATENCY_DIR))
y_all = L.y.astype(np.int32)
X_nov = np.hstack([np.load(L.CACHE / "x_base_no_v.npy"), np.load(L.CACHE / "group_b.npy"),
                   np.load(L.CACHE / "group_c_30d.npy")]).astype(np.float32)
m = R.fit_lgbm_stage1(X_nov, y_all, np.arange(0, L.TR_END), L.ES_S, L.ES_E, 42)
m.booster_.save_model(str(OUT / "ieee_stage1_d30d_no_v_seed42.txt"), num_iteration=m.best_iteration_)
p_base = m.booster_.predict(X_nov, num_iteration=m.best_iteration_)
z_base = m.booster_.predict(X_nov, num_iteration=m.best_iteration_, raw_score=True)
p_ref = np.load(str(paths.IMPROVEMENT_RESULTS) + "/ieee_cis_gated_gnn_residual_preds.npz")["p_lgbm_full"].astype(np.float64)
print("stage1 trees", m.booster_.num_trees(), "feats", X_nov.shape[1], "max|p - cached ref|", float(np.max(np.abs(p_base - p_ref))))

X_lr = np.load(str(paths.LONGRANGE_OUT) + "/ieee_lr_features.npy")
zo = np.load(str(paths.LONGRANGE_OUT) + "/ieee_oof_causal_logits.npz")
oof_z = zo["oof_z"].astype(np.float64); oof_mask = zo["oof_mask"].astype(bool)
X_s2_tr = np.column_stack([X_lr[oof_mask], oof_z[oof_mask]]).astype(np.float32)
X_s2_es = np.column_stack([X_lr[L.ES_S:L.ES_E], z_base[L.ES_S:L.ES_E]]).astype(np.float32)
bst = R.fit_lgbm_stage2_resid(X_s2_tr, y_all[oof_mask], oof_z[oof_mask], X_s2_es, y_all[L.ES_S:L.ES_E], z_base[L.ES_S:L.ES_E], seed=42 + 500)
bst.save_model(str(OUT / "ieee_stage2_lr_seed42.txt"), num_iteration=bst.best_iteration)
print("stage2 trees", bst.num_trees(), "best_iter", bst.best_iteration)

c20 = np.load(str(paths.SCORECARD_OUT) + "/ieee_gru_k20_preds.npz")
print("k20 keys", c20.files)
pg = c20["gru_k20_gnn"][0].astype(np.float64)
cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200, val_score_quantile=0.95,
                         wave_quantile_lo=0.85, wave_quantile_hi=0.98)
guard = BS.CalmPeriodGuard(cfg).fit(p_base[L.CAL_S:L.CAL_E], pg[L.CAL_S:L.CAL_E])
meta = {"stage1_trees": m.booster_.num_trees(), "stage1_features": int(X_nov.shape[1]),
        "stage2_trees": bst.num_trees(), "alpha": 0.0, "guard": guard.to_dict(),
        "stage1_vs_cached_ref_maxdiff": float(np.max(np.abs(p_base - p_ref))),
        "splits": {"TR_END": L.TR_END, "ES_S": L.ES_S, "CAL_S": L.CAL_S, "TE_S": L.TE_S}}
(OUT / "ieee_models_meta.json").write_text(json.dumps(meta, indent=2, default=str))
np.savez(OUT / "ieee_retrained_preds_seed42.npz", p_base=p_base, z_base=z_base)
print(json.dumps(meta["splits"]), json.dumps(meta["guard"], default=str)[:600])
