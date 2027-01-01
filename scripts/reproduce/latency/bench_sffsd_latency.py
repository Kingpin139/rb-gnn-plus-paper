#!/usr/bin/env python3
"""RG-84: per-transaction streaming latency of the FULL RB-GNN+ architecture on S-FFSD.

Full architecture (commit e1a54e8):
  Layer 1  causal features (tabular + past-only causal, streaming state)
  Layer 2  causal LightGBM  +  K=20 TemporalGRUGNN (single-transaction causal subgraph, k_recent=20)
  Layer 3  sequential long-range residual stage (T-GRAB A/B/C streaming features + residual LightGBM, alpha)
  Layer 4  CalmPeriodGuard (causal rolling wave signal over the last 200 GRU scores)

Method follows the old benchmark (research/hfi-improvement-work/latency/full_system_latency.py):
taskset -c 0, 1 thread (OMP/MKL/torch), time.perf_counter per single transaction, in-process,
200 warm-up + 2,000 timed transactions, state warmed with all earlier rows.

Usage:
  taskset -c 0 python bench_sffsd_latency.py --tag single
  python bench_sffsd_latency.py --throughput 4 --tag tp4     (worker; launched by run_throughput.py)
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse, gc, json, os, platform, resource, sys, time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--tag", default="single")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--throughput", type=int, default=0, help="if >0: throughput mode, this worker's id+1")
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--barrier", default="")
ARGS = ap.parse_args()
T = ARGS.threads
os.environ["OMP_NUM_THREADS"] = str(T)
os.environ["MKL_NUM_THREADS"] = str(T)
os.environ["OPENBLAS_NUM_THREADS"] = str(T)

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(T)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.SFFSD_LIB_DIR))
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.LATENCY_DIR))
from hybrid_fraud.models.causal_graph import CausalGraphHistory, build_causal_event_graph  # noqa
import run_sffsd_gated_gnn_residual as sffsd_ref  # noqa
from torch_geometric.utils import softmax as segment_softmax  # noqa
from sffsd_stream_features import SFFSDCausalStream, SFFSDLongRangeStream  # noqa

torch.set_num_threads(T)
OUT = Path(str(paths.LATENCY_DIR))
TR_END, VA_END = 46728, 62304
PROBE_START = VA_END  # test period, as in the evaluation
K_RECENT = 20
TIME_SCALE = 10000.0
GUARD_W = 200


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "req_per_sec": float(1000.0 / a.mean())}


class TemporalGRUGNN(nn.Module):
    """Exact copy of rg76-tgrab-checks/code/run_exp3_4_sffsd.TemporalGRUGNN (K=20 GRU wave engine)."""

    def __init__(self, in_dim, hidden_dim, gate_state, seed):
        super().__init__()
        self.gnn = sffsd_ref.make_model(in_dim, gate_state, seed=seed)
        self.hidden_dim = hidden_dim
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.hist_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward_single(self, x_all, ei, dt, ed, n_ctx):
        h = self.gnn.input_proj(x_all)
        h_self0 = h
        for layer in self.gnn.layers:
            h = layer(h, ei, dt, edge_dir=ed)
        if ei.size(1) > 0:
            src, dst = ei[0], ei[1]
            w_rec = torch.exp(-dt.clamp(min=0.0))
            w_norm = segment_softmax(torch.log(w_rec.clamp(min=1e-6)), dst, num_nodes=h.size(0))
            msg = self.hist_proj(h_self0[src]) * w_norm.unsqueeze(-1)
            agg = torch.zeros_like(h).index_add(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        h_gru = self.norm(self.gru_cell(agg, h))
        return self.classifier(h_gru[n_ctx: n_ctx + 1])


t_setup = time.time()
df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time", kind="mergesort").reset_index(drop=True)
N = len(df)
meta = json.loads((OUT / "sffsd_models_meta.json").read_text())
ALPHA = float(meta["alpha"])
G = meta["guard"]

# ---- Layer 1 streaming state, warmed with rows [0, PROBE_START)
cstream = SFFSDCausalStream(df, train_end_idx=TR_END)
X_tab_all = np.empty((N, 10), dtype=np.float32)
buf42 = np.empty((1, 42), dtype=np.float32)
for i in range(PROBE_START):
    cstream.featurize(i, buf42)
    X_tab_all[i] = buf42[0, :10]
    cstream.update(i)
mu = X_tab_all[:TR_END].mean(axis=0)
sd0 = X_tab_all[:TR_END].std(axis=0)
sd = np.where(sd0 < 1e-6, 1.0, sd0)
X_scaled = np.clip((X_tab_all[:PROBE_START] - mu) / sd, -10.0, 10.0).astype(np.float32)

# ---- K=20 graph history warmed with rows [0, PROBE_START)
sources = df["Source"].astype(str).to_numpy()
targets = df["Target"].astype(str).to_numpy()
gtimes = df["Time"].to_numpy(dtype=np.float64) / TIME_SCALE
ghist = CausalGraphHistory(k_recent=K_RECENT)
for s0 in range(0, PROBE_START, 16000):
    e0 = min(s0 + 16000, PROBE_START)
    build_causal_event_graph(X_scaled[s0:e0], gtimes[s0:e0], [sources[s0:e0], targets[s0:e0]],
                             k_recent=K_RECENT, history=ghist, return_edge_dir=True)

# ---- Layer 3 long-range streaming state
lstream = SFFSDLongRangeStream(df, train_end=TR_END, label_delay=1000.0)
b40 = np.empty((1, 40), dtype=np.float32)
for i in range(PROBE_START):
    lstream.begin(i)
    lstream.featurize(i, b40)
    lstream.update(i)

# ---- models
stage1 = lgb.Booster(model_file=str(OUT / "sffsd_stage1_lgbm_seed42.txt"))
stage2 = lgb.Booster(model_file=str(OUT / "sffsd_stage2_lr_seed42.txt"))
gate_state = torch.load(str(paths.IMPROVEMENT_RESULTS) + "/sffsd_winning_gate_prior.pt",
                        map_location="cpu", weights_only=False)["gate_prior_state_dict"]
torch.manual_seed(42)
gru = TemporalGRUGNN(10, 24, gate_state, 42).eval()

# ---- guard state: warm the rolling window with GRU scores of the 200 rows before PROBE_START.
# Use cached seed-42 K=20 GRU probabilities (the guard only thresholds them).
pg_cached = np.load(str(paths.TGRAB_RESULTS) + "/preds_sweep.npz")["gru_k20"][0].astype(np.float64)
guard_hist = deque((pg_cached[PROBE_START - GUARD_W:PROBE_START] >= G["gru_prob_threshold"]).astype(np.float64),
                   maxlen=GUARD_W)

log("setup done", round(time.time() - t_setup, 1), "s")

x42 = np.empty((1, 42), dtype=np.float32)
xlr = np.empty((1, 41), dtype=np.float32)
xs_buf = np.empty((1, 10), dtype=np.float32)
SUBG = []


def L1_features(i):
    cstream.featurize(i, x42)
    return x42


def L1_update(i):
    cstream.update(i)


def L2_lgbm(x):
    return float(stage1.predict(x, raw_score=True, num_threads=T)[0])


def L2_gru(i):
    # node features = scaled tabular columns of this transaction
    xs_buf[0] = np.clip((x42[0, :10] - mu) / sd, -10.0, 10.0)
    xa, ei, dt, n_ctx, ed = build_causal_event_graph(
        xs_buf, gtimes[i:i + 1], [sources[i:i + 1], targets[i:i + 1]],
        k_recent=K_RECENT, history=ghist, return_edge_dir=True)
    SUBG.append((int(xa.shape[0]), int(ei.shape[1])))
    with torch.no_grad():
        lg = gru.forward_single(xa, ei, dt, ed, n_ctx)
        return float(F.softmax(lg, dim=-1)[0, 1])


def L3_features(i):
    lstream.begin(i)
    lstream.featurize(i, b40)
    return b40


def L3_update(i):
    lstream.update(i)


def L3_stage2(xl, z1):
    xlr[0, :40] = xl[0]
    xlr[0, 40] = z1
    d = float(stage2.predict(xlr, raw_score=True, num_threads=T)[0])
    z2 = z1 + ALPHA * d
    return 1.0 / (1.0 + np.exp(-np.clip(z2, -30.0, 30.0)))


def L4_guard(p2, pg):
    eps = G["config"]["eps"]
    zl = np.log(min(max(p2, eps), 1 - eps) / (1 - min(max(p2, eps), 1 - eps)))
    zg = np.log(min(max(pg, eps), 1 - eps) / (1 - min(max(pg, eps), 1 - eps)))
    s_l = (zl - G["lgbm_mu"]) / G["lgbm_sd"] - G["lgbm_q_anchor"]
    s_g = (zg - G["gru_mu"]) / G["gru_sd"] - G["gru_q_anchor"]
    sig = float(np.mean(guard_hist)) if guard_hist else 0.0
    w = min(max((sig - G["tau_lo"]) / max(1e-9, G["tau_hi"] - G["tau_lo"]), 0.0), 1.0)
    score = (1.0 - w) * s_l + w * s_g
    guard_hist.append(1.0 if pg >= G["gru_prob_threshold"] else 0.0)
    return score


def full_score(i):
    x = L1_features(i)
    z1 = L2_lgbm(x)
    pg = L2_gru(i)
    xl = L3_features(i)
    p2 = L3_stage2(xl, z1)
    s = L4_guard(p2, pg)
    L1_update(i)
    L3_update(i)
    return s


def full_score_with_reasons(i):
    x = L1_features(i)
    z1 = L2_lgbm(x)
    pg = L2_gru(i)
    xl = L3_features(i)
    p2 = L3_stage2(xl, z1)
    s = L4_guard(p2, pg)
    c1 = stage1.predict(x, pred_contrib=True, raw_score=True, num_threads=T)[0][:-1]
    xlr2 = xlr
    c2 = stage2.predict(xlr2, pred_contrib=True, raw_score=True, num_threads=T)[0][:-1]
    top1 = np.argsort(-np.abs(c1))[:3]
    top2 = np.argsort(-np.abs(c2))[:3]
    L1_update(i)
    L3_update(i)
    return s, top1, top2


def shap_stage1(x):
    c = stage1.predict(x, pred_contrib=True, raw_score=True, num_threads=T)[0][:-1]
    return np.argsort(-np.abs(c))[:3]


def shap_both(x):
    c1 = stage1.predict(x, pred_contrib=True, raw_score=True, num_threads=T)[0][:-1]
    c2 = stage2.predict(xlr, pred_contrib=True, raw_score=True, num_threads=T)[0][:-1]
    return np.argsort(-np.abs(c1))[:3], np.argsort(-np.abs(c2))[:3]


# ----------------------------------------------------------------------------- throughput mode
if ARGS.throughput > 0:
    wid = ARGS.throughput - 1
    n_each = ARGS.n
    start = PROBE_START + wid * (ARGS.warmup + n_each)
    for k in range(ARGS.warmup):
        full_score(start + k)
    # barrier: wait until file ARGS.barrier exists
    Path(ARGS.barrier + f".ready{wid}").write_text("1")
    while not os.path.exists(ARGS.barrier):
        time.sleep(0.001)
    t0 = time.perf_counter()
    for k in range(n_each):
        full_score(start + ARGS.warmup + k)
    el = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("RESULT " + json.dumps({"worker": wid, "n": n_each, "seconds": el, "tx_per_sec": n_each / el,
                                  "peak_rss_mb": rss}))
    sys.exit(0)

# ----------------------------------------------------------------------------- single-core latency
NW, NT = ARGS.warmup, ARGS.n
results = {}
cursor = [PROBE_START]


def timed(fn, n_warm, n_timed, advance=True):
    for _ in range(n_warm):
        fn(cursor[0]); cursor[0] += 1
    out = []
    for _ in range(n_timed):
        i = cursor[0]
        t0 = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t0) * 1000.0)
        cursor[0] += 1
    return out


def timed_parts(n_warm, n_timed):
    """Full pipeline with perf_counter between layers, streaming in order."""
    parts = {k: [] for k in ["L1_causal_features", "L2_causal_lightgbm", "L2_k20_gru_with_subgraph",
                             "L3_longrange_features", "L3_stage2_residual_lgbm", "L4_guard",
                             "state_updates_L1_L3", "total"]}
    pc = time.perf_counter
    for k in range(n_warm + n_timed):
        i = cursor[0]; cursor[0] += 1
        rec = k >= n_warm
        t0 = pc()
        x = L1_features(i)
        t1 = pc()
        z1 = L2_lgbm(x)
        t2 = pc()
        pg = L2_gru(i)
        t3 = pc()
        xl = L3_features(i)
        t4 = pc()
        p2 = L3_stage2(xl, z1)
        t5 = pc()
        s = L4_guard(p2, pg)
        t6 = pc()
        L1_update(i)
        L3_update(i)
        t7 = pc()
        if rec:
            parts["L1_causal_features"].append((t1 - t0) * 1e3)
            parts["L2_causal_lightgbm"].append((t2 - t1) * 1e3)
            parts["L2_k20_gru_with_subgraph"].append((t3 - t2) * 1e3)
            parts["L3_longrange_features"].append((t4 - t3) * 1e3)
            parts["L3_stage2_residual_lgbm"].append((t5 - t4) * 1e3)
            parts["L4_guard"].append((t6 - t5) * 1e3)
            parts["state_updates_L1_L3"].append((t7 - t6) * 1e3)
            parts["total"].append((t7 - t0) * 1e3)
    return parts


log("full end-to-end, timed as one call")
results["full_end_to_end_streaming"] = stats(timed(full_score, NW, NT))

log("full end-to-end with per-layer breakdown")
parts = timed_parts(NW, NT)
results["breakdown"] = {k: stats(v) for k, v in parts.items()}

log("reason codes")
xs_cache = []
results["full_end_to_end_with_top3_reason_codes_stage1_and_stage2"] = stats(timed(full_score_with_reasons, NW, NT))

# reason-code-only cost on precomputed rows (read-only)
rows = []
for k in range(NW + NT):
    i = PROBE_START + k
    b = np.empty((1, 42), dtype=np.float32)
    # use current state (already past these rows; fine for cost only)
    rows.append(b)
results["treeshap_top3_stage1_only"] = stats(timed(lambda i: shap_stage1(x42), NW, NT, advance=False))
results["treeshap_top3_stage1_plus_stage2"] = stats(timed(lambda i: shap_both(x42), NW, NT, advance=False))

sizes = SUBG
out = {
    "tag": ARGS.tag, "dataset": "S-FFSD (77,881 transactions)", "threads": T,
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
    "measured_at_utc": datetime.now(timezone.utc).isoformat(),
    "methodology": {"probe_rows_start": PROBE_START, "warmup_requests_untimed": NW, "timed_requests": NT,
                    "timer": "time.perf_counter per single transaction, in-process",
                    "streaming": "Layer1 causal state, K=20 graph history, long-range state and guard window warmed with all rows before probe; each scored transaction updates all states"},
    "models": {"stage1_trees": stage1.num_trees(), "stage1_features": stage1.num_feature(),
               "stage2_trees": stage2.num_trees(), "stage2_features": stage2.num_feature(), "alpha": ALPHA,
               "gru": "TemporalGRUGNN K=20, hidden 24 (rg76 architecture); freshly initialised weights on the saved gate prior; latency independent of weight values",
               "guard": G},
    "state_sizes": {"graph_history_events": len(ghist.features_list), "graph_history_entity_keys": len(ghist.entity_events),
                    "single_tx_subgraph_nodes_mean": float(np.mean([s[0] for s in sizes])) if sizes else None,
                    "single_tx_subgraph_edges_mean": float(np.mean([s[1] for s in sizes])) if sizes else None,
                    "single_tx_subgraph_nodes_max": int(max(s[0] for s in sizes)) if sizes else None},
    "hardware": {"cpu": next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None),
                 "logical_cpus": os.cpu_count(), "ram_gb": round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1),
                 "load_average_at_end": os.getloadavg()},
    "versions": {"python": platform.python_version(), "torch": torch.__version__, "lightgbm": lgb.__version__, "numpy": np.__version__},
    "torch_num_threads": torch.get_num_threads(),
    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    "results": results,
    "setup_seconds": round(time.time() - t_setup, 1),
}
(OUT / f"sffsd_latency_{ARGS.tag}.json").write_text(json.dumps(out, indent=2))
for k, v in results.items():
    if k == "breakdown":
        for kk, vv in v.items():
            print(f"  breakdown {kk:40s} p50={vv['p50_ms']:.3f} p95={vv['p95_ms']:.3f} p99={vv['p99_ms']:.3f} mean={vv['mean_ms']:.3f}")
    else:
        print(f"{k:60s} p50={v['p50_ms']:.3f} p95={v['p95_ms']:.3f} p99={v['p99_ms']:.3f} mean={v['mean_ms']:.3f} req/s={v['req_per_sec']:.1f}")
log("saved", OUT / f"sffsd_latency_{ARGS.tag}.json")
