#!/usr/bin/env python3
"""Full Hybrid Fraud Intelligence (RB-GNN+) per-transaction scoring latency on CPU.

Dataset: IEEE-CIS (the dataset of the earlier LightGBM latency benchmark, and the one with saved
trained RB-GNN+ weights).

Usage:
  taskset -c 0 python full_system_latency.py --threads 1 --tag 1thread
  python full_system_latency.py --threads 8 --tag allcores

Methodology follows run_unified_eval.py's latency bench: warm causal history of 50,000 rows
(df rows 400,000..449,999), probe rows from 450,000 onward, perf_counter per request, p50/p95/p99/mean,
req/s = 1000 / mean_ms. Here: 200 warm-up requests (untimed) + 2,000 timed requests per component.
Writes only latency/full_system_latency_<tag>.json.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse
import gc
import json
import os
import platform
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(str(paths.OUTPUT_DIR))
LAT = Path(str(paths.LATENCY_DIR))

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--tag", default="run")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--warmup", type=int, default=200)
ARGS = ap.parse_args()
T = ARGS.threads
os.environ["OMP_NUM_THREADS"] = str(T)
os.environ["MKL_NUM_THREADS"] = str(T)

sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

torch.set_num_threads(T)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

import ieee_cis_residual_lib as L  # noqa: E402  (IEEE-CIS GNN protocol: graph builder, model factory)
from hybrid_fraud.data.causal_store import DualClockEntityHistory  # noqa: E402
from hybrid_fraud.data.ieee_cis import load_ieee_cis  # noqa: E402
from hybrid_fraud.models.causal_graph import CausalGraphHistory, build_causal_event_graph  # noqa: E402
from hybrid_fraud.models.tgnn import TGNN  # noqa: E402

# ieee_cis_residual_lib sets torch threads at import; override afterwards.
torch.set_num_threads(T)

WARM_START, PROBE_START = 400_000, 450_000
SEQ_LEN = 20          # Temporal GRU: last 20 transactions of the account (uid) incl. the current one
GRU_DIM = 283         # per-step input = the transaction's 283 base features
N_TOTAL = ARGS.warmup + ARGS.n
BATCH = 100
N_BATCHES = 20


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return {
        "n": int(a.size),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "mean_ms": float(a.mean()),
        "min_ms": float(a.min()),
        "max_ms": float(a.max()),
        "req_per_sec": float(1000.0 / a.mean()),
    }


# ----------------------------------------------------------------------------- data
t_setup = time.time()
log("loading IEEE-CIS raw rows (identity joined) ...")
df_raw = load_ieee_cis(Path(str(paths.IEEE_DATA)))
sp = np.load(paths.IEEE_CACHE / "split_arrays.npz")
assert np.array_equal(df_raw["TransactionID"].to_numpy(), sp["tx_ids"]), "row alignment mismatch"
warm_df = df_raw.iloc[WARM_START:PROBE_START].reset_index(drop=True)
probe_end = PROBE_START + 6 * N_TOTAL + (2 + N_BATCHES) * BATCH + 10
probe_df = df_raw.iloc[PROBE_START:probe_end].reset_index(drop=True)
probe_rows = [probe_df.iloc[[i]] for i in range(len(probe_df))]
probe_t = probe_df["TransactionDT"].to_numpy(dtype=np.float64)

C = paths.IEEE_CACHE
xb = np.load(C / "x_base_no_v.npy")
xv = np.load(C / "x_v.npy")
mu = xb[: L.TR_END].mean(0)
sd = xb[: L.TR_END].std(0)
sd = np.where(sd < 1e-6, 1.0, sd)
x_std = np.clip((xb - mu) / sd, -10, 10).astype(np.float32)
base_tab = np.hstack([xb, xv]).astype(np.float32)  # 622 raw transaction columns
ENTS = L.ENTS
UID = np.asarray(ENTS[0]).astype(str)
log("data ready", round(time.time() - t_setup, 1), "s")

# ----------------------------------------------------------------------------- Layer 1 store
store = DualClockEntityHistory(smoothing_k=20.0)
w_times = warm_df["TransactionDT"].to_numpy(dtype=np.float64)
t0 = time.time()
store.featurize_stream(warm_df, labels=warm_df["isFraud"].to_numpy(dtype=np.float64),
                       label_available_at=w_times + 30.0 * 86400.0)
store_warm_s = time.time() - t0

# ----------------------------------------------------------------------------- models
booster = lgb.Booster(model_file=str(LAT / "ieee_d30d_with_v_lgbm_seed17.txt"))
N_FEAT = booster.num_feature()

ck = torch.load(L.CKPT, map_location="cpu", weights_only=False)
gnn = L.new_model(283, 42)
gnn.load_state_dict(ck["full_model_state_dict"])
gnn.eval()


class TemporalGRUEngine(nn.Module):
    """Repo TGNN (GRU) over the account's recent transaction sequence + a fraud head."""

    def __init__(self, in_dim=GRU_DIM, hidden=64):
        super().__init__()
        self.tgnn = TGNN(in_channels=in_dim, hidden_channels=hidden, num_layers=1, dropout=0.1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, seq):
        return self.head(self.tgnn(seq)).squeeze(-1)


torch.manual_seed(42)
gru = TemporalGRUEngine().eval()


class LearnedGate(nn.Module):
    """Per-transaction gate: 3 engine probabilities + logits + disagreement -> softmax weights over engines."""

    def __init__(self, d_in=8, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, p):
        pc = p.clamp(1e-6, 1 - 1e-6)
        lg = torch.log(pc / (1 - pc))
        x = torch.cat([p, lg, (p[:, :1] - p[:, 1:2]).abs(), (p[:, 1:2] - p[:, 2:3]).abs()], dim=1)
        w = torch.softmax(self.net(x), dim=1)
        return (w * p).sum(1), w


gate = LearnedGate().eval()
_cal = json.load(open(paths.IMPROVEMENT_RESULTS / "stats_calibration_latency.json"))["calibration"]["D_30d_with_v"]["platt"]
PLATT_A, PLATT_B = float(_cal["coef"]), float(_cal["intercept"])

# ----------------------------------------------------------------------------- graph + sequence history
ghist = CausalGraphHistory(k_recent=L.K_RECENT)
t0 = time.time()
for s in range(0, PROBE_START, L.WIN):
    e = min(s + L.WIN, PROBE_START)
    build_causal_event_graph(x_std[s:e], L.times[s:e], [c[s:e] for c in ENTS], k_recent=L.K_RECENT,
                             history=ghist, return_edge_dir=True)
graph_warm_s = time.time() - t0
GRAPH_EVENTS = len(ghist.features_list)
GRAPH_KEYS = len(ghist.entity_events)

seq_hist: dict = {}
for i in range(PROBE_START):
    d = seq_hist.get(UID[i])
    if d is None:
        d = deque(maxlen=SEQ_LEN)
        seq_hist[UID[i]] = d
    d.append(i)
SEQ_ENTITIES = len(seq_hist)
log("histories ready; graph events", GRAPH_EVENTS, "keys", GRAPH_KEYS, "seq entities", SEQ_ENTITIES)


# ----------------------------------------------------------------------------- component functions
def f_layer1(i):
    g = PROBE_START + i
    h, o = store.featurize_group(probe_rows[i], t=float(probe_t[i]), include_outcomes=True)
    x = np.empty((1, N_FEAT), dtype=np.float32)
    x[0, :622] = base_tab[g]
    x[0, 622:680] = h[0]
    x[0, 680:692] = o[0]
    return x


def f_lgbm(x):
    return float(booster.predict(x, num_threads=T)[0])


SUBGRAPH_SIZES = []


def f_gnn(i, update=True):
    g = PROBE_START + i
    xa, ei, dt, n_ctx, ed = build_causal_event_graph(
        x_std[g:g + 1], L.times[g:g + 1], [c[g:g + 1] for c in ENTS], k_recent=L.K_RECENT,
        history=ghist, return_edge_dir=True)
    SUBGRAPH_SIZES.append((int(xa.shape[0]), int(ei.shape[1])))
    with torch.no_grad():
        lg = gnn(xa, ei, edge_dt=dt, time_scale=L.TIME_SCALE, edge_dir=ed)[n_ctx:]
        return float(torch.sigmoid(lg).reshape(-1)[0])


def _build_readonly(g):
    """Same neighbourhood the causal builder produces for a single event, without mutating history."""
    t_cur = float(L.times[g])
    ctx, edges = {}, []
    seen = set()
    ncol = len(ENTS)
    for c_idx, col in enumerate(ENTS):
        val = col[g]
        if val is None or val == "":
            continue
        dq = ghist.entity_events.get((c_idx, str(val)))
        if not dq:
            continue
        cand = [(tp, gi) for tp, gi in dq if tp < t_cur][-L.K_RECENT:]
        d_val = 1.0 - 2.0 * (c_idx / (ncol - 1))
        for tp, gi in cand:
            if gi not in ctx:
                ctx[gi] = len(ctx)
            if gi not in seen:
                seen.add(gi)
                edges.append((ctx[gi], len(ctx), t_cur - tp, d_val))
    n_ctx = len(ctx)
    if n_ctx:
        xa = np.concatenate([np.stack([ghist.features_list[k] for k in ctx]), x_std[g:g + 1]]).astype(np.float32)
    else:
        xa = x_std[g:g + 1]
    if edges:
        ei = torch.tensor([[e[0] for e in edges], [e[1] for e in edges]], dtype=torch.long)
        dt = torch.tensor([e[2] for e in edges], dtype=torch.float32)
        ed = torch.tensor([e[3] for e in edges], dtype=torch.float32)
    else:
        ei = torch.zeros((2, 0), dtype=torch.long); dt = torch.zeros(0); ed = torch.zeros(0)
    return torch.from_numpy(xa), ei, dt, n_ctx, ed


def f_gru(i, update=True):
    g = PROBE_START + i
    u = UID[g]
    d = seq_hist.get(u)
    idx = list(d) if d is not None else []
    idx = [j for j in idx if L.times[j] < L.times[g] or j < g][-(SEQ_LEN - 1):] + [g]
    seq = np.zeros((1, SEQ_LEN, GRU_DIM), dtype=np.float32)
    seq[0, SEQ_LEN - len(idx):] = x_std[idx]
    with torch.no_grad():
        p = float(torch.sigmoid(gru(torch.from_numpy(seq)))[0])
    if update:
        if d is None:
            d = deque(maxlen=SEQ_LEN)
            seq_hist[u] = d
        d.append(g)
    return p


def f_gate(p3):
    with torch.no_grad():
        fused, w = gate(torch.tensor([p3], dtype=torch.float32))
        s = float(fused[0])
    s = min(max(s, 1e-6), 1 - 1e-6)
    z = PLATT_A * np.log(s / (1 - s)) + PLATT_B
    return float(1.0 / (1.0 + np.exp(-z)))


def f_shap(x):
    contrib = booster.predict(x, pred_contrib=True, num_threads=T)[0]
    c = contrib[:-1]
    top = np.argsort(-c)[:3]
    return [(int(j), float(c[j])) for j in top]


def e2e_seq_noshap(i):
    x = f_layer1(i)
    p1 = f_lgbm(x)
    p2 = f_gnn(i)
    p3 = f_gru(i)
    return f_gate([p1, p2, p3])


def e2e_par_noshap(i):
    x = f_layer1(i)
    a = POOL.submit(f_lgbm, x)
    b = POOL.submit(f_gnn, i)
    c = POOL.submit(f_gru, i)
    p1, p2, p3 = a.result(), b.result(), c.result()
    return f_gate([p1, p2, p3])


POOL = ThreadPoolExecutor(max_workers=3)
CURSOR = [0]  # next unused probe offset for calls that append to graph/sequence history


def adv(fn):
    i = CURSOR[0]
    CURSOR[0] += 1
    return fn(i)


def e2e_seq(i):
    x = f_layer1(i)
    p1 = f_lgbm(x)
    p2 = f_gnn(i)
    p3 = f_gru(i)
    s = f_gate([p1, p2, p3])
    r = f_shap(x)
    return s, r


def e2e_par(i):
    x = f_layer1(i)
    a = POOL.submit(f_lgbm, x)
    b = POOL.submit(f_gnn, i)
    c = POOL.submit(f_gru, i)
    p1, p2, p3 = a.result(), b.result(), c.result()
    s = f_gate([p1, p2, p3])
    r = f_shap(x)
    return s, r


def time_requests(fn, n_warm, n_timed, offset=0):
    for k in range(n_warm):
        fn(offset + k)
    out = []
    for k in range(n_timed):
        i = offset + n_warm + k
        t0 = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


results = {}
NW, NT = ARGS.warmup, ARGS.n

# Components that mutate history advance through the probe stream; read-only ones reuse rows.
log("Layer 1")
results["1_layer1_causal_features"] = stats(time_requests(lambda i: f_layer1(i), NW, NT))

log("LightGBM")
xs = [f_layer1(i) for i in range(N_TOTAL)]
results["2_causal_lightgbm_predict_only"] = stats(time_requests(lambda i: f_lgbm(xs[i]), NW, NT))
results["2b_layer1_plus_causal_lightgbm"] = stats(
    time_requests(lambda i: f_lgbm(f_layer1(i)), NW, NT))

log("GNN")
results["3_rbgnn_plus_with_subgraph_build"] = stats(time_requests(lambda i: adv(lambda j: f_gnn(j, update=True)), NW, NT))

log("GRU")
results["4_temporal_gru_with_sequence_fetch"] = stats(time_requests(lambda i: adv(lambda j: f_gru(j, update=True)), NW, NT))

log("gate")
rng = np.random.default_rng(0)
p3s = rng.uniform(0.001, 0.999, size=(N_TOTAL, 3)).tolist()
results["5_gate_plus_platt_calibration"] = stats(time_requests(lambda i: f_gate(p3s[i]), NW, NT))

log("shap")
results["6_treeshap_top3_reason_codes"] = stats(time_requests(lambda i: f_shap(xs[i]), NW, NT))

log("e2e sequential")
results["7a_full_end_to_end_sequential"] = stats(time_requests(lambda i: adv(e2e_seq), NW, NT))

log("e2e parallel (threads)")
results["7b_full_end_to_end_parallel_threads"] = stats(time_requests(lambda i: adv(e2e_par), NW, NT))

# state update of Layer 1 store (needed so the next transaction sees this one), measured separately
log("e2e sequential, no reason codes")
results["7c_full_end_to_end_sequential_without_treeshap"] = stats(time_requests(lambda i: adv(e2e_seq_noshap), NW, NT))

log("e2e parallel, no reason codes")
results["7d_full_end_to_end_parallel_threads_without_treeshap"] = stats(time_requests(lambda i: adv(e2e_par_noshap), NW, NT))

log("store update")
labels = probe_df["isFraud"].to_numpy(dtype=np.float64)
upd = []
for k in range(N_TOTAL):
    t0 = time.perf_counter()
    store.update(probe_rows[k], labels=labels[k:k + 1], label_available_at=np.array([probe_t[k] + 30 * 86400.0]))
    upd.append((time.perf_counter() - t0) * 1000.0)
results["layer1_store_update_after_scoring"] = stats(upd[NW:])

# ----------------------------------------------------------------------------- batch of 100
log("batch 100")


def batch_seq(start):
    CURSOR[0] = start + BATCH
    return [e2e_seq(start + k) for k in range(BATCH)]


def batch_lgbm_only(start):
    rows = np.vstack([f_layer1(start + k) for k in range(BATCH)])
    p = booster.predict(rows, num_threads=T)
    sh = booster.predict(rows, pred_contrib=True, num_threads=T)
    return p, sh


bstart = PROBE_START + N_TOTAL
# extend probe rows if needed
need = 6 * N_TOTAL + (2 + N_BATCHES) * BATCH
if need > len(probe_rows):
    raise RuntimeError("not enough probe rows")

bt = []
for b in range(2 + N_BATCHES):
    s = 6 * N_TOTAL + b * BATCH
    t0 = time.perf_counter()
    batch_seq(s)
    bt.append((time.perf_counter() - t0) * 1000.0 / BATCH)
results["8_batch100_full_sequential_per_tx"] = stats(bt[2:])
results["8_batch100_full_sequential_per_tx"]["batch_size"] = BATCH

bl = []
for b in range(2 + N_BATCHES):
    s = 6 * N_TOTAL + b * BATCH
    t0 = time.perf_counter()
    batch_lgbm_only(s)
    bl.append((time.perf_counter() - t0) * 1000.0 / BATCH)
results["8b_batch100_layer1_plus_lightgbm_plus_treeshap_per_tx"] = stats(bl[2:])

# neighbourhood sizes for the record
sizes = SUBGRAPH_SIZES

import resource  # noqa: E402
out = {
    "tag": ARGS.tag,
    "threads": T,
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
    "measured_at_utc": datetime.now(timezone.utc).isoformat(),
    "dataset": "IEEE-CIS (590,540 transactions)",
    "methodology": {
        "warm_history_rows_layer1": PROBE_START - WARM_START,
        "layer1_warm_rows_range": [WARM_START, PROBE_START],
        "probe_rows_start": PROBE_START,
        "warmup_requests_untimed": NW,
        "timed_requests": NT,
        "timer": "time.perf_counter per single request, in-process (no HTTP/FastAPI overhead)",
        "req_per_sec": "1000 / mean_ms (single sequential client)",
        "earlier_reference": "run_unified_eval.py: D_30d_with_v LightGBM + causal store, 50,000 warm rows, 500 requests, num_threads=1",
    },
    "state_sizes": {
        "layer1_store_warm_rows": PROBE_START - WARM_START,
        "gnn_graph_history_events": GRAPH_EVENTS,
        "gnn_graph_history_entity_keys": GRAPH_KEYS,
        "gnn_single_tx_subgraph_nodes_mean": float(np.mean([s[0] for s in sizes])),
        "gnn_single_tx_subgraph_edges_mean": float(np.mean([s[1] for s in sizes])),
        "gnn_single_tx_subgraph_nodes_max": int(max(s[0] for s in sizes)),
        "gru_sequence_entities": SEQ_ENTITIES,
        "gru_seq_len": SEQ_LEN,
        "gru_input_dim": GRU_DIM,
        "lgbm_features": int(N_FEAT),
        "lgbm_trees": int(booster.num_trees()),
    },
    "weights": {
        "causal_lightgbm": "trained for this benchmark with the run_unified_eval.py D_30d_with_v baseline recipe (seed 17); saved to latency/ieee_d30d_with_v_lgbm_seed17.txt",
        "rb_gnn_plus": f"trained weights loaded from {L.CKPT} (IEEE-CIS learned causal gate model, seed 42)",
        "temporal_gru": "freshly initialised weights: repo TGNN (GRU, hidden 64) + linear head; no trained Temporal GRU checkpoint exists. Latency does not depend on weight values.",
        "learned_gate": "freshly initialised small MLP gate (8->16->3 softmax) + trained Platt coefficients from results/stats_calibration_latency.json (D_30d_with_v). The evaluated 'Fusion' in the repo is a LightGBM stacker, not this gate.",
    },
    "hardware": {
        "cpu": next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None),
        "logical_cpus": os.cpu_count(),
        "ram_gb": round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1),
        "platform": platform.platform(),
        "load_average_at_end": os.getloadavg(),
    },
    "versions": {"python": platform.python_version(), "torch": torch.__version__,
                 "lightgbm": lgb.__version__, "numpy": np.__version__},
    "torch_num_threads": torch.get_num_threads(),
    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    "results": results,
    "setup_seconds": round(time.time() - t_setup, 1),
}
(LAT / f"full_system_latency_{ARGS.tag}.json").write_text(json.dumps(out, indent=2))
for k, v in results.items():
    print(f"{k:55s} p50={v['p50_ms']:.3f} p95={v['p95_ms']:.3f} p99={v['p99_ms']:.3f} mean={v['mean_ms']:.3f} req/s={v['req_per_sec']:.1f}")
log("saved", LAT / f"full_system_latency_{ARGS.tag}.json")
