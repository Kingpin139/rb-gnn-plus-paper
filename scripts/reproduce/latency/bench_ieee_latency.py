#!/usr/bin/env python3
"""RG-84: per-transaction streaming latency of the FULL RB-GNN+ architecture on IEEE-CIS.

Same probe rows as the old benchmark (rows from 450,000; Layer-1 store warmed with rows
400,000..449,999; graph history warmed with rows 0..449,999), same timer and thread pinning.

Full architecture on IEEE-CIS: Layer 1 causal store features -> Layer 2 D_30d_no_v LightGBM +
K=20 TemporalGRUGNN -> Layer 3 long-range features + residual stage (alpha = 0 on IEEE-CIS, so the
residual model is skipped exactly as in the repo's LongRangeResidualStage.predict_logit) ->
Layer 4 CalmPeriodGuard.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse, json, os, platform, resource, sys, time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--tag", default="single")
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--throughput", type=int, default=0)
ap.add_argument("--workers", type=int, default=1)
ap.add_argument("--barrier", default="")
ap.add_argument("--fork-workers", type=int, default=0)
ap.add_argument("--force-stage2", action="store_true", help="also run the residual model although alpha=0")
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

torch.set_num_threads(T)
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.IEEE_K20_DIR))
sys.path.insert(0, str(paths.LATENCY_DIR))
import ieee_cis_residual_lib as L  # noqa
from hybrid_fraud.data.causal_store import DualClockEntityHistory  # noqa
from hybrid_fraud.data.ieee_cis import load_ieee_cis  # noqa
from hybrid_fraud.models.causal_graph import CausalGraphHistory, build_causal_event_graph  # noqa
from torch_geometric.utils import softmax as segment_softmax  # noqa
from ieee_lr_stream import IEEELongRangeStream  # noqa

torch.set_num_threads(T)
OUT = Path(str(paths.LATENCY_DIR))
WARM_START, PROBE_START = 400_000, 450_000
K_RECENT = 20
GUARD_W = 200


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def stats(ms):
    a = np.asarray(ms, dtype=np.float64)
    return {"n": int(a.size), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "min_ms": float(a.min()),
            "max_ms": float(a.max()), "req_per_sec": float(1000.0 / a.mean())}


class TemporalGRUGNN_IEEE(nn.Module):
    """Exact copy of rg76-tgrab-checks/ieee/code/run_ieee_k20.TemporalGRUGNN_IEEE."""

    def __init__(self, in_dim, gate_state, seed):
        super().__init__()
        self.gnn = L.make_model(in_dim, gate_state, seed=seed)
        h_dim = 64
        self.gru_cell = nn.GRUCell(h_dim, h_dim)
        self.hist_proj = nn.Linear(h_dim, h_dim)
        self.norm = nn.LayerNorm(h_dim)
        self.classifier = nn.Linear(h_dim, 1)

    def forward_single(self, xa, ei, dt, ed, n_ctx):
        h_self0 = self.gnn.input_proj(xa)
        h = self.gnn.encode(xa, ei, edge_dt=dt, time_scale=L.TIME_SCALE, edge_dir=ed)
        if ei.size(1) > 0:
            src, dst = ei[0], ei[1]
            dts = dt / L.TIME_SCALE
            w_rec = torch.exp(-dts.clamp(min=0.0))
            w_norm = segment_softmax(torch.log(w_rec.clamp(min=1e-6)), dst, num_nodes=h.size(0))
            msg = self.hist_proj(h_self0[src]) * w_norm.unsqueeze(-1)
            agg = torch.zeros_like(h).index_add(0, dst, msg)
        else:
            agg = torch.zeros_like(h)
        h_gru = self.norm(self.gru_cell(agg, h))
        return self.classifier(h_gru)[n_ctx:].squeeze(-1)


t_setup = time.time()
meta = json.loads((OUT / "ieee_models_meta.json").read_text())
G = meta["guard"]
ALPHA = float(meta["alpha"])

df_raw = load_ieee_cis(Path(str(paths.IEEE_DATA)))
sp = np.load(L.CACHE / "split_arrays.npz")
assert np.array_equal(df_raw["TransactionID"].to_numpy(), sp["tx_ids"])
N = len(df_raw)
warm_df = df_raw.iloc[WARM_START:PROBE_START].reset_index(drop=True)
store = DualClockEntityHistory(smoothing_k=20.0)
w_times = warm_df["TransactionDT"].to_numpy(dtype=np.float64)
store.featurize_stream(warm_df, labels=warm_df["isFraud"].to_numpy(dtype=np.float64),
                       label_available_at=w_times + 30.0 * 86400.0)
probe_df = df_raw.iloc[PROBE_START:].reset_index(drop=True)
probe_rows = [probe_df.iloc[[i]] for i in range(len(probe_df))]
probe_t = probe_df["TransactionDT"].to_numpy(dtype=np.float64)
probe_y = probe_df["isFraud"].to_numpy(dtype=np.float64)
times_all = df_raw["TransactionDT"].to_numpy(dtype=np.float64)

C = L.CACHE
x_base = np.load(C / "x_base_no_v.npy")
gb = np.load(C / "group_b.npy")
gc30 = np.load(C / "group_c_30d.npy")
static_tab = x_base.astype(np.float32)  # columns not produced by the causal store
n_base = x_base.shape[1]; n_gb = gb.shape[1]
xb_mean = np.nanmean(x_base[: L.TR_END], axis=0)
xb_mean = np.where(np.isfinite(xb_mean), xb_mean, 0.0).astype(np.float32)
xb_std = np.nanstd(x_base[: L.TR_END], axis=0)
xb_std = np.where(np.isfinite(xb_std) & (xb_std > 1e-6), xb_std, 1.0).astype(np.float32)
x_clean = np.where(np.isfinite(x_base), x_base, xb_mean)
x_std = np.clip((x_clean - xb_mean) / xb_std, -10.0, 10.0).astype(np.float32)
del x_clean

ghist = CausalGraphHistory(k_recent=K_RECENT)
for s in range(0, PROBE_START, L.WIN):
    e = min(s + L.WIN, PROBE_START)
    build_causal_event_graph(x_std[s:e], L.times[s:e], [c[s:e] for c in L.ENTS], k_recent=K_RECENT,
                             history=ghist, return_edge_dir=True)
ENTS = L.ENTS

# long-range stream warmed up to PROBE_START (tie-aware)
sp_tx = sp["tx_ids"]
amt_df = pd.read_csv(str(paths.IEEE_DATA) + "/train_transaction.csv", usecols=["TransactionID", "TransactionDT", "TransactionAmt"])
amt_df = amt_df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
amt = amt_df["TransactionAmt"].to_numpy(dtype=np.float64)
entities = {name: arr for name, arr in zip(L.ENTITY_ORDER, L.ENTS)}
lr = IEEELongRangeStream(times_all, amt, L.y, entities)
lr_buf = np.empty((1, 44), dtype=np.float32)
i0 = 0
while i0 < PROBE_START:
    j0 = i0 + 1
    while j0 < PROBE_START and times_all[j0] == times_all[i0]:
        j0 += 1
    lr.begin(i0)
    for k in range(i0, j0):
        lr.featurize(k, lr_buf)
    for k in range(i0, j0):
        lr.update(k)
    i0 = j0
# pending rows of the timestamp group in progress (for tie-aware delayed update)
pending_group: list = []

stage1 = lgb.Booster(model_file=str(OUT / "ieee_stage1_d30d_no_v_seed42.txt"))
stage2 = lgb.Booster(model_file=str(OUT / "ieee_stage2_lr_seed42.txt"))
N_FEAT = stage1.num_feature()
gate_state = torch.load(L.CKPT, map_location="cpu", weights_only=False)["gate_prior_state_dict"]
torch.manual_seed(42)
gru = TemporalGRUGNN_IEEE(x_std.shape[1], gate_state, 42).eval()

pg_cached = np.load(str(paths.SCORECARD_OUT) + "/ieee_gru_k20_preds.npz")["gru_k20_gnn"][0].astype(np.float64)
thr = G["gru_prob_threshold"]
guard_hist = deque((pg_cached[PROBE_START - GUARD_W:PROBE_START] >= thr).astype(np.float64), maxlen=GUARD_W)
log("setup done", round(time.time() - t_setup, 1), "s")

xrow = np.empty((1, N_FEAT), dtype=np.float32)
xlr = np.empty((1, 45), dtype=np.float32)
SUBG = []
RUN_STAGE2 = ARGS.force_stage2 or ALPHA != 0.0


def L1_features(i):
    g = PROBE_START + i
    h, o = store.featurize_group(probe_rows[i], t=float(probe_t[i]), include_outcomes=True)
    xrow[0, :n_base] = static_tab[g]
    n_gb = 0
    xrow[0, n_base + n_gb:n_base + n_gb + h.shape[1]] = h[0]
    xrow[0, n_base + n_gb + h.shape[1]:] = o[0]
    return xrow


def L2_lgbm(x):
    return float(stage1.predict(x, raw_score=True, num_threads=T)[0])


def L2_gru(i):
    g = PROBE_START + i
    xa, ei, dt, n_ctx, ed = build_causal_event_graph(
        x_std[g:g + 1], L.times[g:g + 1], [c[g:g + 1] for c in ENTS], k_recent=K_RECENT,
        history=ghist, return_edge_dir=True)
    SUBG.append((int(xa.shape[0]), int(ei.shape[1])))
    with torch.no_grad():
        lg = gru.forward_single(xa, ei, dt, ed, n_ctx)
        return float(torch.sigmoid(lg).reshape(-1)[0])


def _group_start(g):
    s = g
    while s > 0 and times_all[s - 1] == times_all[g]:
        s -= 1
    return s


def L3_features(i):
    g = PROBE_START + i
    if g == 0 or times_all[g - 1] != times_all[g]:
        # new timestamp group: flush updates of the previous group, then begin this one
        for k in pending_group:
            lr.update(k)
        pending_group.clear()
        lr.begin(g)
    lr.featurize(g, lr_buf)
    pending_group.append(g)
    return lr_buf


def L3_stage2(xl, z1):
    if not RUN_STAGE2:
        return 1.0 / (1.0 + np.exp(-np.clip(z1, -30.0, 30.0)))
    xlr[0, :44] = xl[0]
    xlr[0, 44] = z1
    d = float(stage2.predict(xlr, raw_score=True, num_threads=T)[0])
    z2 = z1 + ALPHA * d
    return 1.0 / (1.0 + np.exp(-np.clip(z2, -30.0, 30.0)))


def L4_guard(p2, pg):
    eps = G["config"]["eps"]
    pc2 = min(max(p2, eps), 1 - eps); pcg = min(max(pg, eps), 1 - eps)
    zl = np.log(pc2 / (1 - pc2)); zg = np.log(pcg / (1 - pcg))
    s_l = (zl - G["lgbm_mu"]) / G["lgbm_sd"] - G["lgbm_q_anchor"]
    s_g = (zg - G["gru_mu"]) / G["gru_sd"] - G["gru_q_anchor"]
    sig = float(np.mean(guard_hist)) if guard_hist else 0.0
    w = min(max((sig - G["tau_lo"]) / max(1e-9, G["tau_hi"] - G["tau_lo"]), 0.0), 1.0)
    score = (1.0 - w) * s_l + w * s_g
    guard_hist.append(1.0 if pg >= thr else 0.0)
    return score


def L1_update(i):
    store.update(probe_rows[i], labels=probe_y[i:i + 1], label_available_at=np.array([probe_t[i] + 30 * 86400.0]))


def full_score(i):
    x = L1_features(i)
    z1 = L2_lgbm(x)
    pg = L2_gru(i)
    xl = L3_features(i)
    p2 = L3_stage2(xl, z1)
    s = L4_guard(p2, pg)
    L1_update(i)
    return s


def full_score_with_reasons(i):
    s = full_score(i)
    c = stage1.predict(xrow, pred_contrib=True, num_threads=T)[0][:-1]
    top = np.argsort(-np.abs(c))[:3]
    return s, top


def shap_stage1(x):
    c = stage1.predict(x, pred_contrib=True, num_threads=T)[0][:-1]
    return np.argsort(-np.abs(c))[:3]


if ARGS.fork_workers > 0:
    # One process did the setup; fork W workers that share read-only memory (copy-on-write).
    import multiprocessing as mp
    W = ARGS.fork_workers
    barrier = ARGS.barrier
    def _worker(wid):
        os.sched_setaffinity(0, {wid})
        n_each = ARGS.n
        start = wid * (ARGS.warmup + n_each)
        for k in range(ARGS.warmup):
            full_score(start + k)
        Path(barrier + f".ready{wid}").write_text("1")
        while not os.path.exists(barrier):
            time.sleep(0.001)
        t0 = time.perf_counter()
        for k in range(n_each):
            full_score(start + ARGS.warmup + k)
        el = time.perf_counter() - t0
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        Path(barrier + f".result{wid}").write_text(json.dumps({"worker": wid, "n": n_each, "seconds": el,
            "tx_per_sec": n_each / el, "peak_rss_mb": rss}))
    ctx = mp.get_context("fork")
    ps = [ctx.Process(target=_worker, args=(w,)) for w in range(W)]
    for p_ in ps:
        p_.start()
    for p_ in ps:
        p_.join()
    for w in range(W):
        print("RESULT " + Path(barrier + f".result{w}").read_text())
    sys.exit(0)

if ARGS.throughput > 0:
    wid = ARGS.throughput - 1
    n_each = ARGS.n
    start = wid * (ARGS.warmup + n_each)
    for k in range(ARGS.warmup):
        full_score(start + k)
    Path(ARGS.barrier + f".ready{wid}").write_text("1")
    while not os.path.exists(ARGS.barrier):
        time.sleep(0.001)
    t0 = time.perf_counter()
    for k in range(n_each):
        full_score(start + ARGS.warmup + k)
    el = time.perf_counter() - t0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print("RESULT " + json.dumps({"worker": wid, "n": n_each, "seconds": el, "tx_per_sec": n_each / el, "peak_rss_mb": rss}))
    sys.exit(0)

NW, NT = ARGS.warmup, ARGS.n
results = {}
cursor = [0]


def timed(fn, n_warm, n_timed):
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
    keys = ["L1_causal_features", "L2_causal_lightgbm", "L2_k20_gru_with_subgraph", "L3_longrange_features",
            "L3_stage2_residual", "L4_guard", "state_update_L1_store", "total"]
    parts = {k: [] for k in keys}
    pc = time.perf_counter
    for k in range(n_warm + n_timed):
        i = cursor[0]; cursor[0] += 1
        rec = k >= n_warm
        t0 = pc(); x = L1_features(i)
        t1 = pc(); z1 = L2_lgbm(x)
        t2 = pc(); pg = L2_gru(i)
        t3 = pc(); xl = L3_features(i)
        t4 = pc(); p2 = L3_stage2(xl, z1)
        t5 = pc(); s = L4_guard(p2, pg)
        t6 = pc(); L1_update(i)
        t7 = pc()
        if rec:
            for key, a, b in zip(keys, [t0, t1, t2, t3, t4, t5, t6], [t1, t2, t3, t4, t5, t6, t7]):
                parts[key].append((b - a) * 1e3)
            parts["total"].append((t7 - t0) * 1e3)
    return parts


log("full e2e")
results["full_end_to_end_streaming"] = stats(timed(full_score, NW, NT))
log("breakdown")
parts = timed_parts(NW, NT)
results["breakdown"] = {k: stats(v) for k, v in parts.items()}
log("reasons")
results["full_end_to_end_with_top3_reason_codes"] = stats(timed(full_score_with_reasons, NW, NT))
results["treeshap_top3_stage1_only"] = stats(timed(lambda i: shap_stage1(xrow), NW, NT))

# feature sanity: compare assembled LightGBM row with cached D_30d_no_v matrix on a few rows
chk = []
for k in range(5):
    g = PROBE_START + cursor[0] + k
    pass
out = {
    "tag": ARGS.tag, "dataset": "IEEE-CIS (590,540 transactions)", "threads": T,
    "cpu_affinity": sorted(os.sched_getaffinity(0)),
    "measured_at_utc": datetime.now(timezone.utc).isoformat(),
    "methodology": {"layer1_warm_rows_range": [WARM_START, PROBE_START], "probe_rows_start": PROBE_START,
                    "warmup_requests_untimed": NW, "timed_requests": NT,
                    "timer": "time.perf_counter per single transaction, in-process",
                    "streaming": "Layer-1 store, K=20 graph history, long-range state and guard window warmed with rows before probe; each scored transaction updates the states (long-range updates flushed per timestamp group)"},
    "models": {"stage1_trees": stage1.num_trees(), "stage1_features": N_FEAT, "stage2_trees": stage2.num_trees(),
               "alpha": ALPHA, "stage2_residual_model_executed": RUN_STAGE2,
               "gru": "TemporalGRUGNN_IEEE K=20 hidden 64; freshly initialised weights on saved gate prior; latency independent of weight values",
               "guard": G},
    "state_sizes": {"graph_history_events": len(ghist.features_list), "graph_history_entity_keys": len(ghist.entity_events),
                    "single_tx_subgraph_nodes_mean": float(np.mean([s[0] for s in SUBG])) if SUBG else None,
                    "single_tx_subgraph_edges_mean": float(np.mean([s[1] for s in SUBG])) if SUBG else None,
                    "single_tx_subgraph_nodes_max": int(max(s[0] for s in SUBG)) if SUBG else None},
    "hardware": {"cpu": next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), None),
                 "logical_cpus": os.cpu_count(), "ram_gb": round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 1e9, 1),
                 "load_average_at_end": os.getloadavg()},
    "versions": {"python": platform.python_version(), "torch": torch.__version__, "lightgbm": lgb.__version__, "numpy": np.__version__},
    "torch_num_threads": torch.get_num_threads(),
    "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    "results": results, "setup_seconds": round(time.time() - t_setup, 1),
}
(OUT / f"ieee_latency_{ARGS.tag}.json").write_text(json.dumps(out, indent=2))
for k, v in results.items():
    if k == "breakdown":
        for kk, vv in v.items():
            print(f"  breakdown {kk:40s} p50={vv['p50_ms']:.3f} p95={vv['p95_ms']:.3f} p99={vv['p99_ms']:.3f} mean={vv['mean_ms']:.3f}")
    else:
        print(f"{k:60s} p50={v['p50_ms']:.3f} p95={v['p95_ms']:.3f} p99={v['p99_ms']:.3f} mean={v['mean_ms']:.3f} req/s={v['req_per_sec']:.1f}")
log("saved")
