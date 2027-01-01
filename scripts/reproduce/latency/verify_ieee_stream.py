"""Verify streaming IEEE-CIS long-range features equal the cached batch features."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.LATENCY_DIR))
import ieee_cis_residual_lib as L
from ieee_lr_stream import IEEELongRangeStream

entities = {name: arr for name, arr in zip(L.ENTITY_ORDER, L.ENTS)}
sp_tx = np.load(L.CACHE / "split_arrays.npz")["tx_ids"]
df = pd.read_csv(str(paths.IEEE_DATA) + "/train_transaction.csv", usecols=["TransactionID", "TransactionDT", "TransactionAmt"])
df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
assert np.array_equal(df["TransactionID"].to_numpy(), sp_tx)
amt = df["TransactionAmt"].to_numpy(dtype=np.float64)
times = L.times.astype(np.float64)
y = L.y
ref = np.load(str(paths.LONGRANGE_OUT) + "/ieee_lr_features.npy")
st = IEEELongRangeStream(times, amt, y, entities)
out = np.zeros_like(ref)
buf = np.empty((1, 44), dtype=np.float32)
n = len(times)
t0 = time.time()
i = 0
while i < n:
    j = i + 1
    while j < n and times[j] == times[i]:
        j += 1
    st.begin(i)
    for k in range(i, j):
        st.featurize(k, buf); out[k] = buf[0]
    for k in range(i, j):
        st.update(k)
    i = j
print("rows", n, "sec", round(time.time() - t0, 1), "shape", ref.shape, "max abs diff", float(np.max(np.abs(out - ref))))
