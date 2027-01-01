import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import sys, time, gc
import numpy as np, pandas as pd
sys.path.insert(0, str(paths.SRC_DIR))
from hybrid_fraud.data.ibm_aml import (IBM_AML_GRAPH_FEATURES, IBM_AML_TABULAR_FEATURES, IBMAMLPreprocessor,
    add_ibm_aml_tabular_features, compute_ibm_aml_causal_graph_features, load_ibm_aml_dataset)
from hybrid_fraud.models.causal_graph import split_after_ties
from hybrid_fraud.models.ibm_aml_fusion import IBMAMLFusionConfig
t0=time.time()
raw_df = load_ibm_aml_dataset(str(paths.IBM_AML_DATA) + "/HI-Small_Trans.csv")
print("loaded", len(raw_df), time.time()-t0)
cfg = IBMAMLFusionConfig()
df = raw_df.copy()
ts = pd.to_datetime(df["Timestamp"], format="%Y/%m/%d %H:%M", errors="coerce")
df["_ts_sec"] = ts.astype("int64") // 10**9
df = df.sort_values("_ts_sec", kind="mergesort").reset_index(drop=True)
print("same order as loader:", np.array_equal(df["_ts_sec"].to_numpy(), raw_df["_ts_sec"].to_numpy()))
n = len(df); n_train = int(n*0.70); n_val = int(n*0.15)
preproc = IBMAMLPreprocessor.fit(df.iloc[:n_train])
df = add_ibm_aml_tabular_features(df, preproc)
df = compute_ibm_aml_causal_graph_features(df)
print("features", time.time()-t0, df.shape)
s1 = split_after_ties(df["_event_time_hr"].to_numpy(dtype=np.float64)[:n_train], cfg.stage1_train_frac)
print("split", n_train, s1, n_train-s1, n_val, n-n_train-n_val)
print("boundary ties: train/val", df["_ts_sec"].iloc[n_train-1]==df["_ts_sec"].iloc[n_train], "val/test", df["_ts_sec"].iloc[n_train+n_val-1]==df["_ts_sec"].iloc[n_train+n_val])
cols = list(IBM_AML_TABULAR_FEATURES)+list(IBM_AML_GRAPH_FEATURES)
X = df[cols].to_numpy(dtype=np.float32)
y = df["Is Laundering"].to_numpy(dtype=np.int64)
np.savez(str(paths.OUTPUT_DIR / 'ibm_aml_residual') + "/ibm_cache.npz", X=X, y=y,
  t_hr=df["_event_time_hr"].to_numpy(dtype=np.float64), ts=df["_ts_sec"].to_numpy(dtype=np.int64),
  src=df["_src_acct"].astype(str).to_numpy(), dst=df["_dst_acct"].astype(str).to_numpy(),
  amt=df["Amount Paid"].to_numpy(dtype=np.float64), cols=np.array(cols), split=np.array([n_train, s1, n_val]))
print("saved", time.time()-t0, "fraud", y[:n_train].sum(), y[n_train:n_train+n_val].sum(), y[n_train+n_val:].sum())
