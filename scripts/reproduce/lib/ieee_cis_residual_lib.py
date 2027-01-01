#!/usr/bin/env python3
"""IEEE-CIS gated GNN (initialized from the reproduced learned causal gate) + residual-signal analysis.

Same disciplined protocol as run_sffsd_gated_gnn_residual.py, on the IEEE-CIS leak-free split used by
run_learned_causal_gate_ablation.py (413,378 / 44,290 val_es / 44,291 val_cal / 88,581 test; no_v 283
GNN inputs; D_30d_no_v = no_v + Group B + 30-day-delayed Group C causal features for LightGBM).

Read-only reuse of cache/ arrays. Writes only under <workspace>/hfi-improvement-work/results/.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

THREADS = int(os.environ.get("TORCH_NUM_THREADS", "4"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve

REPO_ROOT = Path(str(paths.REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
from hybrid_fraud.models.causal_graph import CausalGraphHistory, build_causal_event_graph  # noqa: E402
from hybrid_fraud.models.rbgnn_plus import RBGNNPlus  # noqa: E402

torch.set_num_threads(THREADS)
SEED = 42
CACHE = Path(str(paths.IEEE_CACHE))
RESULTS = Path(str(paths.IMPROVEMENT_RESULTS))
CKPT = RESULTS / "ieee_cis_winning_gate_prior.pt"
OUT = RESULTS / "ieee_cis_gated_gnn_residual.json"
TIME_SCALE = 86400.0
WIN = 8192
K_RECENT = 5
DAY = 86400.0

ENTITY_ORDER = ["uid", "card1", "device", "p_email", "address"]  # as in the ablation
GROUP_B_NAMES = (
    [f"{p}_{s}" for p in ["uid", "card1", "address", "p_email", "r_email", "device"]
     for s in ["cnt_past", "amt_mean_past", "amt_std_past", "amt_zscore", "amt_ratio", "secs_since_last"]]
    + [f"{p}_{s}_{w}" for p in ["card1", "device", "p_email"] for w in ["1h", "24h", "7d"] for s in ["cnt", "amt_sum"]]
    + ["card1_distinct_devices_past", "card1_distinct_emails_past", "device_distinct_cards_past",
       "p_email_distinct_cards_past"]
)
GROUP_C_NAMES = [f"{p}_{s}" for p in ["uid", "card1", "address", "p_email", "r_email", "device"]
                 for s in ["fraud_te", "resolved_labels"]]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def recall_at_fpr(y, p, f):
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.where(fpr <= f)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def metrics(y, p) -> Dict[str, float]:
    y = np.asarray(y, dtype=np.int64)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return {
        "pr_auc": round(float(average_precision_score(y, p)), 6),
        "roc_auc": round(float(roc_auc_score(y, p)), 6),
        "recall_at_1pct_fpr": round(recall_at_fpr(y, p, 0.01), 6),
        "recall_at_5pct_fpr": round(recall_at_fpr(y, p, 0.05), 6),
        "brier": round(float(brier_score_loss(y, p)), 6),
        "n": int(len(y)), "n_pos": int(y.sum()), "fraud_rate": round(float(y.mean()), 6),
    }


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- data
sp = np.load(CACHE / "split_arrays.npz")
y = sp["y"].astype(np.int64)
times = sp["times"].astype(np.float64)
N = len(y)
TR_END = int(np.where(sp["train"])[0][-1]) + 1
ES_S, ES_E = int(np.where(sp["val_es"])[0][0]), int(np.where(sp["val_es"])[0][-1]) + 1
CAL_S, CAL_E = int(np.where(sp["val_cal"])[0][0]), int(np.where(sp["val_cal"])[0][-1]) + 1
TE_S, TE_E = int(np.where(sp["test"])[0][0]), int(np.where(sp["test"])[0][-1]) + 1
VAL_S, VAL_E = ES_S, CAL_E

z_ent = np.load(CACHE / "ieee_entities.npz", allow_pickle=True)
ENTS = [np.asarray(z_ent[c]).astype(str) for c in ENTITY_ORDER]


def block_cuts():
    raw = [int(round(TR_END * i / 5)) for i in range(6)]
    cuts = [0]
    for c in raw[1:-1]:
        while c < TR_END and times[c] == times[c - 1]:
            c += 1
        cuts.append(c)
    cuts.append(TR_END)
    return cuts


CUTS = block_cuts()
S1_END = CUTS[1]  # first of 5 chronological train blocks = S1; S2 = surviving rows [S1_END, TR_END)


def prebuild(start, end, hist, x_std, ents):
    wins = []
    for s in range(start, end, WIN):
        e = min(end, s + WIN)
        xa, ei, dt, n_ctx, ed = build_causal_event_graph(
            x_std[s:e], times[s:e], [c[s:e] for c in ents], k_recent=K_RECENT, history=hist, return_edge_dir=True)
        wins.append((xa, ei, dt, ed, n_ctx, s, e))
    return wins


def build_all_windows(x_std, ents):
    hist = CausalGraphHistory(k_recent=K_RECENT)
    w = []
    for a, b in [(0, TR_END), (ES_S, ES_E), (CAL_S, CAL_E), (TE_S, TE_E)]:
        w += prebuild(a, b, hist, x_std, ents)
    return w


# ----------------------------------------------------------------------------- GNN
def new_model(in_dim, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    return RBGNNPlus(in_dim=in_dim, hidden_dim=64, out_dim=1, num_layers=2, dropout=0.15, use_memory=False,
                     bidirectional=False, init_lambda=1.0, causal_mode="learned", gate_hidden_dim=16)


def gate_keys(model):
    return [k for k in model.state_dict() if ".causal_gate." in k]


def make_model(in_dim, gate_state=None, seed=SEED):
    m = new_model(in_dim, seed)
    if gate_state is not None:
        sd = m.state_dict()
        for k, v in gate_state.items():
            assert k in sd and sd[k].shape == v.shape, k
            sd[k] = v.detach().clone()
        m.load_state_dict(sd)
    return m


def train_gnn(wins, in_dim, train_end, *, init_gate=None, freeze_gate=False, seed=SEED, tag="", epochs=12):
    """Exact loop/hparams of run_learned_causal_gate_ablation.run_ieee_cis learned arm, restricted to
    training windows with start < train_end, early-stopped on val_es PR-AUC."""
    model = make_model(in_dim, init_gate, seed)
    if freeze_gate:
        for n_, p_ in model.named_parameters():
            if ".causal_gate." in n_:
                p_.requires_grad_(False)
    n_pos = max(1, int(y[:train_end].sum()))
    n_neg = max(1, int(train_end - n_pos))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(20.0, n_neg / n_pos)], dtype=torch.float32))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    es_wins = [w for w in wins if ES_S <= w[5] < ES_E]
    best_ap, best_ep, best_state, bad = -1.0, 0, None, 0
    curve = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for xa, ei, dt, ed, n_ctx, s, e in wins:
            if s >= train_end:
                continue
            # A window may straddle train_end (e.g. S1_END=82676 is not a multiple of WIN=8192).
            # Only rows [s, min(e, train_end)) contribute to the loss. The graph is strictly causal
            # (edges only from earlier events to later ones), so later rows inside the window cannot
            # influence the representations/logits of the earlier rows that are scored.
            lim = min(e, train_end) - s
            opt.zero_grad(set_to_none=True)
            logits = model(xa, ei, edge_dt=dt, time_scale=TIME_SCALE, edge_dir=ed)[n_ctx:].squeeze(-1)[:lim]
            loss = crit(logits, torch.from_numpy(y[s:s + lim].astype(np.float32)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        p_es = score_windows(model, es_wins)[0]
        ap = float(average_precision_score(y[ES_S:ES_E], p_es))
        curve.append(round(ap, 6))
        log(f"  [{tag}] epoch {ep} val_es_pr={ap:.6f}")
        if ap > best_ap + 1e-5:
            best_ap, best_ep, bad = ap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    model.load_state_dict(best_state)
    if freeze_gate and init_gate is not None:
        sd = model.state_dict()
        for k, v in init_gate.items():
            assert torch.equal(sd[k], v), f"frozen gate changed: {k}"
    info = {"best_epoch": best_ep, "best_val_es_pr_auc": round(best_ap, 6),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "n_trainable": int(sum(p.numel() for p in params)), "gate_frozen": freeze_gate,
            "train_rows_end": int(train_end), "val_es_pr_auc_by_epoch": curve,
            "elapsed_sec": round(time.time() - t0, 1)}
    return model, info


def score_windows(model, wins, want_extra=False):
    model.eval()
    ps, embs, gates = [], [], []
    with torch.no_grad():
        for xa, ei, dt, ed, n_ctx, s, e in wins:
            h = model.encode(xa, ei, edge_dt=dt, time_scale=TIME_SCALE, edge_dir=ed)
            logit_ = model.classifier(h)[n_ctx:].squeeze(-1)
            ps.append(torch.sigmoid(logit_).numpy().astype(np.float64))
            if want_extra:
                embs.append(h[n_ctx:].numpy())
                g = np.zeros(e - s, dtype=np.float64)
                if ei.size(1) > 0:
                    # mean incoming gate over layers, per window event
                    hh = model.input_proj(xa)
                    dts = dt / TIME_SCALE
                    from hybrid_fraud.models.causal_graph import compute_causal_edge_features
                    ef = compute_causal_edge_features(ei, dts, hh.size(0), edge_dir=ed)
                    dst = ei[1].numpy()
                    acc = np.zeros(hh.size(0))
                    cnt = np.zeros(hh.size(0))
                    for layer in model.layers:
                        hs = layer.lin_msg(hh[ei[0]])
                        hd = layer.lin_msg(hh[ei[1]])
                        gv = layer.causal_gate(hs, hd, ei, dts, hh.size(0), edge_dir=ed, edge_feats=ef).numpy()
                        np.add.at(acc, dst, gv)
                        np.add.at(cnt, dst, 1.0)
                        hh = layer(hh, ei, dts, edge_dir=ed, edge_feats=ef)
                    mg = np.where(cnt > 0, acc / np.maximum(cnt, 1), 0.0)
                    g = mg[n_ctx:]
                gates.append(g)
    p = np.concatenate(ps)
    if want_extra:
        return p, np.concatenate(embs), np.concatenate(gates)
    return (p,)


def score_all(model, wins, want_extra=False):
    """Scores every row in chronological order (train, val_es, val_cal, test are contiguous)."""
    out = score_windows(model, wins, want_extra)
    return out


def gnn_metrics(p):
    return {"val_es": metrics(y[ES_S:ES_E], p[ES_S:ES_E]), "val_cal": metrics(y[CAL_S:CAL_E], p[CAL_S:CAL_E]),
            "val_full": metrics(y[VAL_S:VAL_E], p[VAL_S:VAL_E]), "test": metrics(y[TE_S:TE_E], p[TE_S:TE_E])}


def layer_edge_gates(model, wins):
    from hybrid_fraud.models.causal_graph import compute_causal_edge_features
    rows = []
    indeg = np.zeros(N, dtype=np.float64)
    with torch.no_grad():
        for xa, ei, dt, ed, n_ctx, s, e in wins:
            if ei.size(1) == 0:
                continue
            dst_local = ei[1].numpy() - n_ctx
            inwin = dst_local >= 0
            cnt = np.bincount(dst_local[inwin], minlength=e - s)[: e - s]
            indeg[s:e] = cnt
            hh = model.input_proj(xa)
            dts = dt / TIME_SCALE
            ef = compute_causal_edge_features(ei, dts, hh.size(0), edge_dir=ed)
            rec = {"pos": s + dst_local[inwin], "dt_sec": dt.numpy()[inwin], "dir": ed.numpy()[inwin]}
            for li, layer in enumerate(model.layers):
                hs = layer.lin_msg(hh[ei[0]])
                hd = layer.lin_msg(hh[ei[1]])
                rec[f"g{li}"] = layer.causal_gate(hs, hd, ei, dts, hh.size(0), edge_dir=ed, edge_feats=ef).numpy()[inwin]
                hh = layer(hh, ei, dts, edge_dir=ed, edge_feats=ef)
            rows.append(pd.DataFrame(rec))
    return pd.concat(rows, ignore_index=True), indeg


def _stat(v):
    return {"mean_open": round(float(np.mean(v)), 6), "std": round(float(np.std(v)), 6),
            "frac_above_0.5": round(float(np.mean(v > 0.5)), 6), "n_edges": int(len(v))}


REL = {1.0: "uid", 0.5: "card1", 0.0: "device", -0.5: "p_email", -1.0: "address"}


def gate_diagnostics(model, wins):
    E, indeg = layer_edge_gates(model, wins)
    E["split"] = np.where(E.pos < TR_END, "train", np.where(E.pos < VAL_E, "val", "test"))
    E["lag_bin"] = pd.cut(E.dt_sec / DAY, bins=[0, 1 / 24, 1, 7, 30, np.inf], right=True,
                          labels=["<=1h", "1h-1d", "1d-7d", "7d-30d", ">30d"]).astype(str)
    E["relation"] = [REL.get(round(float(d), 3), f"dir={d:.2f}") for d in E.dir]
    res: Dict[str, Any] = {
        "n_incoming_edges_to_window_events": int(len(E)),
        "note": ("gate g in (0,1); open rate = mean g. edge relation from edge_dir: entity columns "
                 "[uid, card1, device, p_email, address] map to dir [+1, +0.5, 0, -0.5, -1]; an edge kept for "
                 "several relations carries the dir of the first relation that produced it. lag = seconds between "
                 "the neighbour event and the scored event."),
    }
    for li in ["g0", "g1"]:
        d: Dict[str, Any] = {s_: _stat(E.loc[E.split == s_, li].to_numpy()) for s_ in ["train", "val", "test"]}
        d["by_relation"] = {k: _stat(g[li].to_numpy()) for k, g in E.groupby("relation")}
        d["by_time_lag"] = {k: _stat(g[li].to_numpy()) for k, g in E.groupby("lag_bin")}
        d["by_relation_and_split"] = {f"{k}|{s_}": _stat(g[li].to_numpy()) for (k, s_), g in E.groupby(["relation", "split"])}
        res[f"layer{li[1:]}"] = d
    return res, indeg


# ----------------------------------------------------------------------------- LightGBM
def fit_lgbm_arms(X, tr_rows, seed):
    """Arms A-D protocol (run_ieee_part1.py): early stopping on val_es."""
    clf = lgb.LGBMClassifier(n_estimators=1200, learning_rate=0.05, num_leaves=127, min_child_samples=50,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                             random_state=seed, n_jobs=THREADS, verbose=-1)
    clf.fit(X[tr_rows], y[tr_rows], eval_set=[(X[ES_S:ES_E], y[ES_S:ES_E])], eval_metric="average_precision",
            callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)])
    return clf


def fit_lgbm_stack(X, tr_rows, seed=42):
    """Stacking-check protocol (run_learned_causal_gate_ablation.py)."""
    params = {"objective": "binary", "metric": "average_precision", "learning_rate": 0.03, "num_leaves": 63,
              "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.7,
              "reg_alpha": 1.0, "reg_lambda": 5.0, "n_jobs": THREADS, "verbose": -1, "seed": seed}
    dtr = lgb.Dataset(X[tr_rows], label=y[tr_rows])
    des = lgb.Dataset(X[ES_S:ES_E], label=y[ES_S:ES_E], reference=dtr)
    bst = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[des],
                    callbacks=[lgb.early_stopping(75, verbose=False)])
    return bst


def predict(m, X):
    if isinstance(m, lgb.Booster):
        return m.predict(X, num_iteration=m.best_iteration)
    return m.predict_proba(X)[:, 1]


def gain_table(m, cols):
    booster = m.booster_ if hasattr(m, "booster_") else m
    gains = booster.feature_importance(importance_type="gain")
    splits = booster.feature_importance(importance_type="split")
    tot = max(1e-12, float(gains.sum()))
    return sorted([{"feature": c, "gain": round(float(g), 3), "gain_share": round(float(g) / tot, 6), "splits": int(s)}
                   for c, g, s in zip(cols, gains, splits)], key=lambda r: -r["gain"])


def lgbm_metrics(p):
    return gnn_metrics(p)


# ----------------------------------------------------------------------------- residual helpers
def flag_at_fpr(yy, p, target):
    fpr, tpr, thr = roc_curve(yy, p)
    ok = np.where(fpr <= target)[0]
    i = ok[np.argmax(tpr[ok])]
    t = thr[i]
    return p >= t, float(t)


def overlap(yy, fg, fl):
    pos = yy == 1
    g = fg & pos
    l = fl & pos
    return {"n_fraud": int(pos.sum()), "gnn_caught": int(g.sum()), "lgbm_caught": int(l.sum()),
            "both_caught": int((g & l).sum()), "gnn_only": int((g & ~l).sum()), "lgbm_only": int((l & ~g).sum()),
            "neither": int((pos & ~g & ~l).sum()), "union_caught": int((g | l).sum()),
            "gnn_flagged_total": int(fg.sum()), "lgbm_flagged_total": int(fl.sum()),
            "gnn_fpr": round(float((fg & (yy == 0)).sum() / max(1, (yy == 0).sum())), 6),
            "lgbm_fpr": round(float((fl & (yy == 0)).sum() / max(1, (yy == 0).sum())), 6)}
