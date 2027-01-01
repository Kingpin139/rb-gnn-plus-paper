"""Verify streaming S-FFSD features equal the batch extractors used in the evaluation."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, str(paths.SFFSD_LIB_DIR))
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LONGRANGE_DIR))
sys.path.insert(0, str(paths.LATENCY_DIR))
import run_sffsd_ablation as base
import sffsd_longrange_features as LRF
from sffsd_stream_features import SFFSDCausalStream, SFFSDLongRangeStream

df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time", kind="mergesort").reset_index(drop=True)
tr_end = 46728
times = df["Time"].to_numpy()
print("rows", len(df), "duplicate timestamps", int(len(times) - len(np.unique(times))))
feat_df, tab_cols, causal_cols, _ = base.extract_sffsd_features(df, train_end_idx=tr_end)
Xb = feat_df[tab_cols + causal_cols].to_numpy(dtype=np.float32)
cs = SFFSDCausalStream(df, train_end_idx=tr_end)
Xs = np.zeros_like(Xb)
buf = np.empty((1, cs.n_feat), dtype=np.float32)
t0 = time.time()
for i in range(len(df)):
    cs.featurize(i, buf); Xs[i] = buf[0]; cs.update(i)
print("causal stream sec", round(time.time() - t0, 1), "max abs diff", float(np.max(np.abs(Xs - Xb))),
      "nan mismatch", int((np.isnan(Xs) != np.isnan(Xb)).sum()))

Xlr, names, groups, _ = LRF.compute_sffsd_longrange_features(df, train_end=tr_end, label_delay=1000.0)
ls = SFFSDLongRangeStream(df, train_end=tr_end, label_delay=1000.0)
Xl = np.zeros_like(Xlr)
b2 = np.empty((1, 40), dtype=np.float32)
t0 = time.time()
for i in range(len(df)):
    ls.begin(i); ls.featurize(i, b2); Xl[i] = b2[0]; ls.update(i)
print("lr cols", Xlr.shape[1], "lr stream sec", round(time.time() - t0, 1), "max abs diff", float(np.max(np.abs(Xl - Xlr))))
