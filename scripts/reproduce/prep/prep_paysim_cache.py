import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, str(paths.SRC_DIR))
from hybrid_fraud.data.paysim import *
from hybrid_fraud.models.causal_graph import split_after_ties
from hybrid_fraud.models.paysim_fusion import PaySimFusionConfig
t0=time.time()
df = load_paysim_dataset(str(paths.PAYSIM_DATA) + "/PS_20174392719_1491204439457_log.csv")
df = add_paysim_tabular_features(df)
df = compute_paysim_causal_graph_features(df)
print("loaded", len(df), time.time()-t0, "sorted:", df["step"].is_monotonic_increasing)
cfg = PaySimFusionConfig()
train_df, val_df, test_df = temporal_split_paysim(df)
n_train, n_val = len(train_df), len(val_df)
s1 = split_after_ties(train_df["step"].to_numpy(dtype=np.float64), cfg.stage1_train_frac)
print("split", n_train, s1, n_train-s1, n_val, len(test_df))
cols = list(PAYSIM_TABULAR_FEATURES)+list(PAYSIM_GRAPH_FEATURES)
X = df[cols].to_numpy(dtype=np.float32)
y = df["isFraud"].to_numpy(dtype=np.int64)
np.savez(str(paths.OUTPUT_DIR / 'paysim_residual') + "/paysim_cache.npz", X=X, y=y,
  step=df["step"].to_numpy(dtype=np.float64), src=df["nameOrig"].astype(str).to_numpy(),
  dst=df["nameDest"].astype(str).to_numpy(), amt=df["amount"].to_numpy(dtype=np.float64),
  cols=np.array(cols), split=np.array([n_train, s1, n_val]))
print("saved", time.time()-t0, "fraud", y[:n_train].sum(), y[n_train:n_train+n_val].sum(), y[n_train+n_val:].sum())
print("steps", df.step.min(), df.step.max(), "boundary steps train/val", df.step.iloc[n_train-1], df.step.iloc[n_train], "val/test", df.step.iloc[n_train+n_val-1], df.step.iloc[n_train+n_val], "s1", df.step.iloc[s1-1], df.step.iloc[s1])
print("orig unique", df.nameOrig.nunique(), "dest unique", df.nameDest.nunique())
