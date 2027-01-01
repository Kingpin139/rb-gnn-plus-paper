#!/usr/bin/env python3
"""S-FFSD gated GNN (initialized from the winning causal-prior gate) + residual-signal analysis.

Read-only reuse of rabobank_sffsd_eval/run_sffsd_ablation.py (split, features, windows, models).
Writes only under <workspace>/hfi-improvement-work/results/.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

THREADS = int(os.environ.get("TORCH_NUM_THREADS", "4"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_curve

sys.path.insert(0, str(paths.SFFSD_LIB_DIR))
import run_sffsd_ablation as base  # noqa: E402

torch.set_num_threads(THREADS)
SEED = 42


def _apply_causal_prior_compat(model, prior):
    """Same prior injection as base.apply_causal_prior_to_gnn, targeting the gate's
    final logit layer. The saved ablation helper names that layer ``gate.mlp[-1]``,
    but the current LearnedCausalGate exposes it as ``gate.out_proj``.
    """
    w_rec = float(prior["w_recency"])
    w_deg = float(prior["w_degree"])
    w_dir = float(prior["w_dir_bias"])
    prior_vec = torch.tensor(
        [
            -0.3 * w_rec,
            -0.5 * w_rec,
            +0.8 * w_rec,
            +0.8 * w_rec,
            +0.6 * w_rec,
            -0.2 * w_rec,
            -0.4 * w_rec,
            +0.6 * w_rec,
            +0.4 * w_deg,
            +0.4 * w_deg,
            +1.0 * w_dir,
            +0.2 * w_deg,
            +0.5 * w_rec,
        ],
        dtype=torch.float32,
    )
    with torch.no_grad():
        for layer in model.layers:
            gate = getattr(layer, "causal_gate", None)
            if gate is None or not isinstance(gate, base.LearnedCausalGate):
                continue
            h_dim = gate.feat_proj.weight.shape[0]
            half = max(1, h_dim // 2)
            gate.feat_proj.weight[:half].add_(0.25 * prior_vec.unsqueeze(0))
            last_lin = gate.mlp[-1] if hasattr(gate, "mlp") else gate.out_proj
            if isinstance(last_lin, torch.nn.Linear):
                last_lin.bias.fill_(0.25)


base.apply_causal_prior_to_gnn = _apply_causal_prior_compat

import torch.nn as nn
import hybrid_fraud.models.rbgnn_plus as rbmod
from hybrid_fraud.models.causal_graph import CAUSAL_EDGE_FEATURE_DIM, compute_causal_edge_features


class HistoricalLearnedCausalGate(nn.Module):
    """Reconstruction of the 8482-parameter learned gate used by the S-FFSD ablation.

    Recorded arm3b_gnn_learned_prior has n_params=8482 and the prior helper indexes
    gate.mlp[-1]. The gate class currently on disk has 6178 parameters and out_proj,
    not mlp. This MLP head matches 8482 parameters and exposes mlp.
    """

    def __init__(self, dim: int, gate_hidden: int = 16, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.gate_hidden = gate_hidden
        self.feat_proj = nn.Linear(CAUSAL_EDGE_FEATURE_DIM, gate_hidden)
        self.src_proj = nn.Linear(dim, gate_hidden, bias=False)
        self.dst_proj = nn.Linear(dim, gate_hidden, bias=False)
        self.diff_scale = nn.Parameter(torch.ones(gate_hidden))
        self.mlp = nn.Sequential(
            nn.Linear(gate_hidden, gate_hidden),
            nn.SiLU(),
            nn.Linear(gate_hidden, gate_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hidden, 1),
        )
        self.raw_temp = nn.Parameter(torch.tensor(0.5413248546))

    def forward(self, h_src, h_dst, edge_index, dt, num_nodes, edge_dir=None, edge_feats=None, h_nodes=None):
        if edge_index.size(1) == 0:
            return dt.new_zeros((0,))
        if edge_feats is None:
            edge_feats = compute_causal_edge_features(edge_index, dt, num_nodes, edge_dir=edge_dir)
        if h_nodes is not None:
            src, dst = edge_index[0], edge_index[1]
            ps = self.src_proj(h_nodes)[src]
            pd = self.dst_proj(h_nodes)[dst]
        else:
            ps = self.src_proj(h_src)
            pd = self.dst_proj(h_dst)
        combined = self.feat_proj(edge_feats) + ps + pd + torch.abs(pd - ps) * self.diff_scale
        logits = self.mlp(combined).squeeze(-1)
        temp = F.softplus(self.raw_temp).clamp(min=0.1)
        return torch.sigmoid(logits / temp)


rbmod.LearnedCausalGate = HistoricalLearnedCausalGate
base.LearnedCausalGate = HistoricalLearnedCausalGate
RESULTS = Path(str(paths.IMPROVEMENT_RESULTS))
CKPT = RESULTS / "sffsd_winning_gate_prior.pt"
OUT = RESULTS / "sffsd_gated_gnn_residual.json"


def log(*a):
    print(*a, flush=True)


def metrics(y, p) -> Dict[str, float]:
    m = base.compute_metrics(y, p)
    m["recall_at_5pct_fpr"] = round(base.recall_at_fpr(y, p, 0.05), 6)
    return m


def gate_keys(model) -> List[str]:
    return [k for k in model.state_dict().keys() if ".causal_gate." in k]


def make_model(in_dim: int, gate_state: Optional[Dict[str, torch.Tensor]] = None, seed: int = SEED):
    base.set_seed(seed)
    model = base.RBGNNPlus(
        in_dim=in_dim, hidden_dim=24, out_dim=2, num_layers=2, dropout=0.15,
        bidirectional=False, causal_mode="learned", gate_hidden_dim=24,
    )
    if gate_state is not None:
        sd = model.state_dict()
        for k, v in gate_state.items():
            assert k in sd and sd[k].shape == v.shape, k
            sd[k] = v.detach().clone()
        model.load_state_dict(sd)
    return model


def train_gnn(windows, n_total, train_end, val_end, in_dim, *, init_gate=None, freeze_gate=False,
              epochs=24, lr=4e-3, seed=SEED, tag=""):
    """Same loop/hparams as base.train_and_score_rbgnn, with optional gate init / freezing."""
    model = make_model(in_dim, init_gate, seed)
    if freeze_gate:
        for n_, p_ in model.named_parameters():
            if ".causal_gate." in n_:
                p_.requires_grad_(False)
    pos_cnt = neg_cnt = 0
    for w in windows:
        s, e = w["start"], w["end"]
        if s >= train_end:
            continue
        lim = min(e, train_end) - s
        lbl = w["labels"][:lim]
        pos_cnt += int((lbl == 1).sum())
        neg_cnt += int((lbl == 0).sum())
    cw = torch.tensor([1.0, neg_cnt / max(1, pos_cnt)], dtype=torch.float32)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    best_ap, best_state, best_ep = -1.0, None, 0
    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        for w in windows:
            s, e = w["start"], w["end"]
            if s >= train_end:
                continue
            lim = min(e, train_end) - s
            lbl = w["labels"][:lim]
            km = lbl < 2
            if not km.any():
                continue
            opt.zero_grad()
            logits, _, _ = base.forward_gnn_with_gate_stats(model, w)
            loss = F.cross_entropy(logits[:lim][km], lbl[km], weight=cw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for w in windows:
                s, e = w["start"], w["end"]
                if e <= train_end or s >= val_end:
                    continue
                lo = max(s, train_end) - s
                hi = min(e, val_end) - s
                lbl = w["labels"][lo:hi]
                km = lbl < 2
                if not km.any():
                    continue
                logits, _, _ = base.forward_gnn_with_gate_stats(model, w)
                ps.append(F.softmax(logits[lo:hi][km], dim=-1)[:, 1].numpy())
                ys.append(lbl[km].numpy())
        ap = float(average_precision_score(np.concatenate(ys), np.concatenate(ps)))
        curve.append(round(ap, 6))
        if ap > best_ap:
            best_ap, best_ep = ap, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if freeze_gate and init_gate is not None:
        sd = model.state_dict()
        for k, v in init_gate.items():
            assert torch.equal(sd[k], v), f"frozen gate changed: {k}"
    probs, embs, gates = score(model, windows, n_total)
    info = {"best_epoch": best_ep, "best_val_pr_auc": round(best_ap, 6),
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "n_trainable": int(sum(p.numel() for p in params)),
            "gate_frozen": freeze_gate, "val_pr_auc_by_epoch": curve}
    log(f"  [{tag}] best_epoch={best_ep} best_val_pr={best_ap:.6f}")
    return model, probs, embs, gates, info


def score(model, windows, n_total, hidden=24):
    model.eval()
    p = np.zeros(n_total, dtype=np.float32)
    emb = np.zeros((n_total, hidden), dtype=np.float32)
    g = np.zeros(n_total, dtype=np.float32)
    with torch.no_grad():
        for w in windows:
            s, e = w["start"], w["end"]
            logits, em, mg = base.forward_gnn_with_gate_stats(model, w)
            p[s:e] = F.softmax(logits, dim=-1)[:, 1].numpy()
            emb[s:e] = em.numpy()
            g[s:e] = mg.numpy()
    return p, emb, g


def layer_gates(model, w):
    out = []
    with torch.no_grad():
        h = model.input_proj(w["x_all"])
        ei, dt, ed = w["edge_index"], w["edge_dt"], w["edge_dir"]
        for layer in model.layers:
            if layer.causal_gate is not None and ei.size(1) > 0:
                src, dst = ei[0], ei[1]
                hs = layer.lin_msg(h[src])
                hd = layer.lin_msg(h[dst])
                out.append(layer.causal_gate(hs, hd, ei, dt, h.size(0), edge_dir=ed).numpy())
            h = layer(h, ei, dt, edge_dir=ed)
    return out


def _stat(v):
    return {"mean": round(float(np.mean(v)), 6), "std": round(float(np.std(v)), 6),
            "frac_above_0.5": round(float(np.mean(v > 0.5)), 6), "n_edges": int(len(v))}


def gate_diagnostics(model, windows, train_end, val_end) -> Dict[str, Any]:
    rows = []
    indeg = []
    for w in windows:
        gs = layer_gates(model, w)
        ei = w["edge_index"]
        n_win = w["end"] - w["start"]
        dst_local_all = ei[1].numpy() - w["n_ctx"]
        cnt = np.bincount(dst_local_all[dst_local_all >= 0], minlength=n_win)[:n_win]
        indeg.append(cnt)
        if not gs:
            continue
        inwin = dst_local_all >= 0
        rec = {"pos": w["start"] + dst_local_all[inwin], "dt": w["edge_dt"].numpy()[inwin] * 10000.0,
               "dir": w["edge_dir"].numpy()[inwin]}
        for li, g in enumerate(gs):
            rec[f"g{li}"] = g[inwin]
        rows.append(pd.DataFrame(rec))
    E = pd.concat(rows, ignore_index=True)
    E["split"] = np.where(E.pos < train_end, "train", np.where(E.pos < val_end, "val", "test"))
    E["lag_bin"] = pd.cut(E.dt, bins=[0, 10, 100, 1000, 5000, np.inf], right=True).astype(str)
    E["edge_type"] = np.where(E.dir > 0, "source_shared", np.where(E.dir < 0, "target_shared", "other"))
    res: Dict[str, Any] = {
        "n_incoming_edges_to_window_events": int(len(E)),
        "note": "gate value g in (0,1) ('open rate' = mean g); dt in raw S-FFSD Time units; edge type from edge_dir (+1 Source-shared, -1 Target-shared)",
    }
    for li in [c for c in E.columns if c in ("g0", "g1", "g2")]:
        d: Dict[str, Any] = {sp: _stat(E.loc[E.split == sp, li].to_numpy()) for sp in ["train", "val", "test"]}
        d["by_edge_type"] = {et: _stat(sub[li].to_numpy()) for et, sub in E.groupby("edge_type")}
        d["by_time_lag"] = {lb: _stat(sub[li].to_numpy()) for lb, sub in E.groupby("lag_bin")}
        d["by_edge_type_and_split"] = {
            f"{et}|{sp}": _stat(sub[li].to_numpy()) for (et, sp), sub in E.groupby(["edge_type", "split"])
        }
        res[f"layer{li[1:]}"] = d
    return res, np.concatenate(indeg)


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def flag_at_fpr(y, p, target):
    """Flag set whose FPR is the largest <= target (same convention as recall_at_fpr / roc_curve)."""
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(fpr <= target)[0]
    i = ok[np.argmax(tpr[ok])]
    t = thr[i]
    return p >= t, float(t)


def overlap(y, p_g, p_l, flag_g, flag_l) -> Dict[str, Any]:
    pos = y == 1
    g = flag_g & pos
    l = flag_l & pos
    return {
        "n_fraud": int(pos.sum()),
        "gnn_caught": int(g.sum()),
        "lgbm_caught": int(l.sum()),
        "both_caught": int((g & l).sum()),
        "gnn_only": int((g & ~l).sum()),
        "lgbm_only": int((l & ~g).sum()),
        "neither": int((pos & ~g & ~l).sum()),
        "union_caught": int((g | l).sum()),
        "gnn_flagged_total": int(flag_g.sum()),
        "lgbm_flagged_total": int(flag_l.sum()),
        "gnn_fpr": round(float((flag_g & (y == 0)).sum() / max(1, (y == 0).sum())), 6),
        "lgbm_fpr": round(float((flag_l & (y == 0)).sum() / max(1, (y == 0).sum())), 6),
    }


CHAR_COLS = ["amount", "src_past_cnt_log", "tgt_past_cnt_log", "src_past_uniq_tgt_log", "tgt_past_uniq_src_log",
             "src_dt_last_log", "tgt_dt_last_log", "pair_dt_last_log", "pair_past_cnt_log", "pair_is_new",
             "src_past_fraud_rate", "tgt_past_fraud_rate", "loc_past_fraud_rate", "type_past_fraud_rate",
             "src_amt_to_mean_ratio", "loc_burst_1000"]


def characterize(idx_rows, groups: Dict[str, np.ndarray], feat_df, extra: Dict[str, np.ndarray]) -> Dict[str, Any]:
    out = {}
    for name, m in groups.items():
        sel = idx_rows[m]
        d = {"n": int(len(sel))}
        if len(sel) > 0:
            for c in CHAR_COLS:
                d[c] = round(float(feat_df[c].to_numpy()[sel].mean()), 6)
            for c, v in extra.items():
                d[c] = round(float(np.asarray(v)[sel].mean()), 6)
        out[name] = d
    return out


def gain_table(model, cols):
    gains = model.booster_.feature_importance(importance_type="gain")
    splits = model.booster_.feature_importance(importance_type="split")
    tot = max(1e-12, float(gains.sum()))
    rows = sorted(
        [{"feature": c, "gain": round(float(g), 3), "gain_share": round(float(g) / tot, 6), "splits": int(s)}
         for c, g, s in zip(cols, gains, splits)],
        key=lambda r: -r["gain"])
    return rows


def main():
    t0 = time.time()
    base.set_seed(SEED)
    df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time").reset_index(drop=True)
    n = len(df)
    labels = df["Labels"].to_numpy(dtype=np.int64)
    times = df["Time"].to_numpy(dtype=np.float64)
    train_end = base.split_after_ties(times, 0.60)
    val_end = base.split_after_ties(times, 0.80)
    s1_end = base.split_after_ties(times[:train_end], 0.55)
    assert times[train_end - 1] < times[train_end] and times[val_end - 1] < times[val_end]
    feat_df, tab_cols, causal_cols, meta = base.extract_sffsd_features(
        df, train_end_idx=train_end, label_allowed_end_idx=train_end)
    all_cols = tab_cols + causal_cols
    ar = np.arange(n)
    tr_mask = (ar < train_end) & (labels < 2)
    s1_mask = (ar < s1_end) & (labels < 2)
    s2_mask = (ar >= s1_end) & (ar < train_end) & (labels < 2)
    va_mask = (ar >= train_end) & (ar < val_end) & (labels < 2)
    te_mask = (ar >= val_end) & (labels < 2)
    y_tr, y_s1, y_s2, y_va, y_te = labels[tr_mask], labels[s1_mask], labels[s2_mask], labels[va_mask], labels[te_mask]
    split_info = {
        "train_rows": [0, int(train_end)], "s1_rows": [0, int(s1_end)], "s2_rows": [int(s1_end), int(train_end)],
        "val_rows": [int(train_end), int(val_end)], "test_rows": [int(val_end), int(n)],
        "labeled": {k: {"n": int(len(v)), "n_pos": int(v.sum()), "fraud_rate": round(float(v.mean()), 6)}
                    for k, v in [("train", y_tr), ("s1", y_s1), ("s2", y_s2), ("val", y_va), ("test", y_te)]},
        "val_to_test_prevalence_ratio": round(float(y_te.mean() / y_va.mean()), 4),
    }
    log("split", split_info)

    R: Dict[str, Any] = {"generated_at_utc": datetime.now(timezone.utc).isoformat(),
                         "dataset": str(paths.SFFSD_DATA) + "/S-FFSD.csv", "threads": THREADS,
                         "split": split_info}

    # ---------------- Arm A: causal LightGBM baselines ----------------
    log("[Arm A] causal LightGBM (full train) + S2-matched")
    m2 = base.train_lgbm(feat_df.loc[tr_mask, all_cols], y_tr, feat_df.loc[va_mask, all_cols], y_va)
    p2 = m2.predict_proba(feat_df[all_cols])[:, 1]
    prior_full = base.extract_causal_prior_from_lgbm(m2, all_cols)
    m2s2 = base.train_lgbm(feat_df.loc[s2_mask, all_cols], y_s2, feat_df.loc[va_mask, all_cols], y_va)
    p2s2 = m2s2.predict_proba(feat_df[all_cols])[:, 1]
    R["arm_a_baseline"] = {
        "causal_lgbm_full_train": {"val": metrics(y_va, p2[va_mask]), "test": metrics(y_te, p2[te_mask]),
                                   "n_features": len(all_cols), "causal_prior_extracted": prior_full},
        "causal_lgbm_s2_matched": {"val": metrics(y_va, p2s2[va_mask]), "test": metrics(y_te, p2s2[te_mask]),
                                   "n_features": len(all_cols)},
    }
    log(json.dumps(R["arm_a_baseline"], indent=1))

    X_tab = feat_df[tab_cols].to_numpy(dtype=np.float32)
    scaler_mean = X_tab[:train_end].mean(axis=0)
    scaler_std = np.where(X_tab[:train_end].std(axis=0) < 1e-6, 1.0, X_tab[:train_end].std(axis=0))
    X_scaled = np.clip((X_tab - scaler_mean) / scaler_std, -10.0, 10.0).astype(np.float32)
    windows = base.build_windowed_graphs(df, X_scaled, window_size=16000, k_recent=5)
    in_dim = X_scaled.shape[1]
    log(f"windows={len(windows)} edges={sum(int(w['edge_index'].size(1)) for w in windows)}")

    # ---------------- Reproduce winning causal-prior gate GNN ----------------
    log("[Reproduce] arm3b learned gate, causal-prior init (original winning run)")
    base.set_seed(SEED)
    m_win, p_win, e_win, g_win, info_win = base.train_and_score_rbgnn(
        windows, n, train_end, val_end, in_dim=in_dim, causal_mode="learned", prior=prior_full)
    win_metrics = {"val": metrics(y_va, p_win[va_mask]), "test": metrics(y_te, p_win[te_mask]), "train_info": info_win}
    ref = json.loads((RESULTS / "rabobank_sffsd_ablation.json").read_text())["datasets"]["s_ffsd"]["arms"]["arm3b_gnn_learned_prior"]
    match = {
        "reference_val_pr_auc": ref["val"]["pr_auc"], "reference_test_pr_auc": ref["test"]["pr_auc"],
        "reference_test_roc_auc": ref["test"]["roc_auc"], "reference_best_epoch": ref["train_info"]["best_epoch"],
        "reproduced_val_pr_auc": win_metrics["val"]["pr_auc"], "reproduced_test_pr_auc": win_metrics["test"]["pr_auc"],
        "reproduced_test_roc_auc": win_metrics["test"]["roc_auc"], "reproduced_best_epoch": info_win["best_epoch"],
    }
    match["exact_match"] = bool(
        abs(match["reproduced_val_pr_auc"] - ref["val"]["pr_auc"]) < 1e-6
        and abs(match["reproduced_test_pr_auc"] - ref["test"]["pr_auc"]) < 1e-6
        and abs(match["reproduced_test_roc_auc"] - ref["test"]["roc_auc"]) < 1e-6)
    gk = gate_keys(m_win)
    gate_state = {k: m_win.state_dict()[k].detach().clone() for k in gk}
    # gate at initialization (before training) for reference
    m_init = make_model(in_dim)
    base.apply_causal_prior_to_gnn(m_init, prior_full)
    torch.save({
        "description": "Trained gate weights of S-FFSD winning arm3b_gnn_learned_prior (causal-prior init), reproduced",
        "gate_prior_state_dict": gate_state,
        "full_model_state_dict": {k: v.detach().clone() for k, v in m_win.state_dict().items()},
        "init_gate_state_dict_before_training": {k: m_init.state_dict()[k].detach().clone() for k in gk},
        "causal_prior_from_lgbm": prior_full,
        "metrics": win_metrics,
        "match_check": match,
    }, CKPT)
    R["winning_gate_prior"] = {"checkpoint": str(CKPT), "gate_param_keys": gk,
                               "n_gate_params": int(sum(v.numel() for v in gate_state.values())),
                               "reproduced_metrics": win_metrics, "match_check": match,
                               "source": "not saved by earlier ablation; reproduced on identical split/seed"}
    log("winning reproduced:", json.dumps(match))

    # ---------------- Arm B: GNN initialized from winning gate ----------------
    log("[Arm B] frozen winning gate")
    m_fr, p_fr, e_fr, g_fr, info_fr = train_gnn(windows, n, train_end, val_end, in_dim,
                                               init_gate=gate_state, freeze_gate=True, tag="frozen")
    log("[Arm B] fine-tuned from winning gate")
    m_ft, p_ft, e_ft, g_ft, info_ft = train_gnn(windows, n, train_end, val_end, in_dim,
                                               init_gate=gate_state, freeze_gate=False, tag="finetune")
    cand = {
        "frozen_winning_gate": (m_fr, p_fr, e_fr, g_fr, info_fr),
        "finetuned_from_winning_gate": (m_ft, p_ft, e_ft, g_ft, info_ft),
    }
    arm_b = {}
    for k, (mm, pp, ee, gg, ii) in cand.items():
        arm_b[k] = {"val": metrics(y_va, pp[va_mask]), "test": metrics(y_te, pp[te_mask]), "train_info": ii}
    selected = max(cand.keys(), key=lambda k: arm_b[k]["val"]["pr_auc"])
    arm_b["selected_by_val_pr_auc"] = selected
    m_sel, p_sel, e_sel, g_sel, info_sel = cand[selected]
    diag, indeg = gate_diagnostics(m_sel, windows, train_end, val_end)
    arm_b["selected_gate_diagnostics"] = diag
    arm_b["winning_run_gate_diagnostics"] = gate_diagnostics(m_win, windows, train_end, val_end)[0]
    # how far did fine-tuning move the gate?
    drift = {}
    for k in gk:
        a = gate_state[k].float()
        b = m_ft.state_dict()[k].float()
        drift[k] = round(float((a - b).norm() / (a.norm() + 1e-12)), 6)
    arm_b["finetune_gate_relative_l2_drift_from_prior"] = drift
    R["arm_b_gated_gnn"] = arm_b
    for k in cand:
        log(k, "VAL", arm_b[k]["val"], "TEST", arm_b[k]["test"])
    log("selected:", selected)

    # ---------------- Arm C: residual signal analysis (out-of-sample Val/Test) ----------------
    log("[Arm C] residual analysis")
    res_c: Dict[str, Any] = {}
    extra_cols = {"graph_in_degree_causal_edges": indeg, "gnn_mean_incoming_gate": g_sel,
                  "gnn_emb_norm": np.linalg.norm(e_sel, axis=1)}
    for split_name, mask, y in [("val", va_mask, y_va), ("test", te_mask, y_te)]:
        pg = p_sel[mask].astype(np.float64)
        pl = p2[mask].astype(np.float64)
        lr_ = logit(pg) - logit(pl)
        pr_ = pg - pl
        idx_rows = np.where(mask)[0]
        d: Dict[str, Any] = {
            "log_odds_residual_logit_gnn_minus_logit_lgbm": {
                "mean": round(float(lr_.mean()), 6), "std": round(float(lr_.std()), 6),
                "mean_fraud": round(float(lr_[y == 1].mean()), 6), "mean_licit": round(float(lr_[y == 0].mean()), 6),
                "residual_alone_pr_auc": round(float(average_precision_score(y, lr_)), 6),
            },
            "prob_residual_gnn_minus_lgbm": {
                "mean": round(float(pr_.mean()), 6), "std": round(float(pr_.std()), 6),
                "mean_fraud": round(float(pr_[y == 1].mean()), 6), "mean_licit": round(float(pr_[y == 0].mean()), 6),
                "residual_alone_pr_auc": round(float(average_precision_score(y, pr_)), 6),
            },
            "pearson_corr_gnn_lgbm_prob": round(float(np.corrcoef(pg, pl)[0, 1]), 6),
            "spearman_corr_gnn_lgbm_prob": round(float(pd.Series(pg).corr(pd.Series(pl), method="spearman")), 6),
        }
        ops = {}
        for f in [0.01, 0.05]:
            fg, tg = flag_at_fpr(y, pg, f)
            fl, tl = flag_at_fpr(y, pl, f)
            o = overlap(y, pg, pl, fg, fl)
            o["gnn_threshold"] = tg
            o["lgbm_threshold"] = tl
            pos = y == 1
            o["characterization_fraud_cases"] = characterize(
                idx_rows, {"gnn_only": fg & ~fl & pos, "lgbm_only": fl & ~fg & pos,
                           "both": fg & fl & pos, "neither": ~fg & ~fl & pos, "all_fraud": pos},
                feat_df, extra_cols)
            ops[f"fpr_{int(f*100)}pct"] = o
        npos = int((y == 1).sum())
        for kname, K in [("top_k_eq_n_fraud", npos), ("top_1pct_rows", max(1, int(round(0.01 * len(y))))),
                         ("top_5pct_rows", max(1, int(round(0.05 * len(y)))))]:
            fg = np.zeros(len(y), bool)
            fl = np.zeros(len(y), bool)
            fg[np.argsort(-pg, kind="stable")[:K]] = True
            fl[np.argsort(-pl, kind="stable")[:K]] = True
            o = overlap(y, pg, pl, fg, fl)
            o["K"] = int(K)
            pos = y == 1
            o["characterization_fraud_cases"] = characterize(
                idx_rows, {"gnn_only": fg & ~fl & pos, "lgbm_only": fl & ~fg & pos,
                           "both": fg & fl & pos, "neither": ~fg & ~fl & pos, "all_fraud": pos},
                feat_df, extra_cols)
            ops[kname] = o
        d["operating_points"] = ops
        res_c[split_name] = d
        for k_, o in ops.items():
            log(f"  {split_name} {k_}: fraud={o['n_fraud']} gnn={o['gnn_caught']} lgbm={o['lgbm_caught']} "
                f"both={o['both_caught']} gnn_only={o['gnn_only']} lgbm_only={o['lgbm_only']}")
    R["arm_c_residual_signal"] = res_c

    # ---------------- Arm C fusion: leak-free S1 -> S2 stacking ----------------
    log("[Arm C] leak-free fusion: stage-1 GNN on S1 (init from winning gate), LightGBM on S2")
    s1_causal = base.train_lgbm(feat_df.loc[s1_mask, all_cols], y_s1, feat_df.loc[va_mask, all_cols], y_va)
    p_s1c = s1_causal.predict_proba(feat_df[all_cols])[:, 1]
    # Leak-free stage-1 init: causal prior extracted from S1-only LightGBM, not the
    # full-train trained gate (that gate saw S2 labels).
    s1_prior = base.extract_causal_prior_from_lgbm(s1_causal, all_cols)
    m_s1_init = make_model(in_dim)
    base.apply_causal_prior_to_gnn(m_s1_init, s1_prior)
    s1_gate_state = {k: m_s1_init.state_dict()[k].detach().clone() for k in gate_keys(m_s1_init)}
    fusion_stage1 = {}
    for mode, frz in [("frozen_winning_gate", True), ("finetuned_from_winning_gate", False)]:
        mm, pp, ee, gg, ii = train_gnn(windows, n, s1_end, val_end, in_dim, init_gate=s1_gate_state,
                                      freeze_gate=frz, tag=f"s1_{mode}")
        fusion_stage1[mode] = (mm, pp, ee, gg, ii)

    def build_fusion_X(pp, ee, gg, pc, top_idx):
        X = feat_df[all_cols].copy()
        X["gnn_prob"] = pp
        X["gnn_logit"] = logit(pp)
        X["gnn_causal_residual_prob"] = pp - pc
        X["gnn_causal_residual_logit"] = logit(pp) - logit(pc)
        X["gnn_neighbor_mean_gate"] = gg
        X["gnn_emb_norm"] = np.linalg.norm(ee, axis=1)
        for c_i in top_idx:
            X[f"gnn_emb_{c_i}"] = ee[:, c_i]
        return X

    fusion = {}
    fusion_models = {}
    for mode, (mm, pp, ee, gg, ii) in fusion_stage1.items():
        top6 = np.argsort(ee[s2_mask].var(axis=0))[::-1][:6].tolist()
        X = build_fusion_X(pp, ee, gg, p_s1c, top6)
        fm = base.train_lgbm(X.loc[s2_mask], y_s2, X.loc[va_mask], y_va)
        pf = fm.predict_proba(X)[:, 1]
        gt = gain_table(fm, list(X.columns))
        gnn_cols = [c for c in X.columns if c.startswith("gnn_")]
        fusion[mode] = {
            "val": metrics(y_va, pf[va_mask]), "test": metrics(y_te, pf[te_mask]),
            "stage1_info": ii, "top6_emb_idx_selected_on_s2": [int(i) for i in top6],
            "n_features": int(X.shape[1]),
            "gnn_signal_gain_share": round(float(sum(r["gain_share"] for r in gt if r["feature"] in gnn_cols)), 6),
            "gnn_signal_feature_importances": [r for r in gt if r["feature"] in gnn_cols],
            "top15_feature_importances_by_gain": gt[:15],
        }
        fusion_models[mode] = (fm, X, pf, mm, top6)
        log(mode, "VAL", fusion[mode]["val"], "TEST", fusion[mode]["test"], "gnn_gain_share", fusion[mode]["gnn_signal_gain_share"])
    fus_sel = max(fusion.keys(), key=lambda k: fusion[k]["val"]["pr_auc"])
    fusion["selected_by_val_pr_auc"] = fus_sel
    fusion["protocol"] = ("Stage-1 GNN trained on S1 labeled rows only, gate initialized from the causal prior extracted from an S1-only causal LightGBM "
                          "(not from the full-train trained gate, which saw S2 labels). "
                          "GNN signals on S2 are out-of-sample for the GNN; residual computed against an S1-trained causal LightGBM; "
                          "Stage-2 LightGBM fit on S2 labeled rows, early-stopped on Val; Test untouched.")
    fusion["s1_causal_prior"] = s1_prior
    fusion["stage1_init"] = "s1_causal_prior_injection"
    R["arm_c_fusion"] = fusion

    # ---------------- Future-perturbation invariance ----------------
    log("[Invariance] scrambling all Test rows, checking Val predictions")
    rng = np.random.default_rng(12345)
    dfp = df.copy()
    tl = n - val_end
    dfp.iloc[val_end:, dfp.columns.get_loc("Amount")] = rng.uniform(0.0, 99999.0, size=tl)
    dfp.iloc[val_end:, dfp.columns.get_loc("Source")] = rng.permutation(dfp["Source"].iloc[val_end:].to_numpy())
    dfp.iloc[val_end:, dfp.columns.get_loc("Target")] = rng.permutation(dfp["Target"].iloc[val_end:].to_numpy())
    dfp.iloc[val_end:, dfp.columns.get_loc("Labels")] = rng.integers(0, 3, size=tl)
    fp, _, _, _ = base.extract_sffsd_features(dfp, train_end_idx=train_end, train_loc_map=meta["train_loc_map"],
                                              train_type_map=meta["train_type_map"], train_prior=meta["train_prior"],
                                              label_allowed_end_idx=train_end)
    vs = slice(train_end, val_end)
    inv: Dict[str, float] = {}
    inv["causal_lgbm_full_train"] = float(np.max(np.abs(m2.predict_proba(fp[all_cols].iloc[vs])[:, 1] - p2[vs])))
    inv["causal_lgbm_s2_matched"] = float(np.max(np.abs(m2s2.predict_proba(fp[all_cols].iloc[vs])[:, 1] - p2s2[vs])))
    Xp = fp[tab_cols].to_numpy(dtype=np.float32)
    Xps = np.clip((Xp - scaler_mean) / scaler_std, -10.0, 10.0).astype(np.float32)
    wp = base.build_windowed_graphs(dfp, Xps, window_size=16000, k_recent=5)
    pw_win = score(m_win, wp, n)[0]
    inv["winning_prior_gnn_reproduced"] = float(np.max(np.abs(pw_win[vs] - p_win[vs])))
    for k, (mm, pp, ee, gg, ii) in cand.items():
        inv[f"arm_b_{k}"] = float(np.max(np.abs(score(mm, wp, n)[0][vs] - pp[vs])))
    p_s1c_p = s1_causal.predict_proba(fp[all_cols])[:, 1]
    for mode, (fm, X, pf, mm, top6) in fusion_models.items():
        pp_, ee_, gg_ = score(mm, wp, n)
        Xp_f = fp[all_cols].copy()
        Xf = build_fusion_X(pp_, ee_, gg_, p_s1c_p, top6)
        Xf[all_cols] = fp[all_cols]
        inv[f"fusion_{mode}"] = float(np.max(np.abs(fm.predict_proba(Xf.iloc[vs])[:, 1] - pf[vs])))
    inv["all_zero"] = bool(all(v == 0.0 for k, v in inv.items() if k != "all_zero"))
    R["future_invariance_max_abs_delta_prob_on_val"] = inv
    log("invariance", inv)

    # ---------------- Verdict ----------------
    b = R["arm_a_baseline"]["causal_lgbm_full_train"]
    b2 = R["arm_a_baseline"]["causal_lgbm_s2_matched"]
    g = arm_b[selected]
    f = fusion[fus_sel]
    def cmp(x, ref_):
        return {"val_pr_auc_delta": round(x["val"]["pr_auc"] - ref_["val"]["pr_auc"], 6),
                "test_pr_auc_delta": round(x["test"]["pr_auc"] - ref_["test"]["pr_auc"], 6),
                "beats_on_both_val_and_test_pr_auc": bool(x["val"]["pr_auc"] > ref_["val"]["pr_auc"] and x["test"]["pr_auc"] > ref_["test"]["pr_auc"])}
    R["verdict"] = {
        "selected_gated_gnn": selected,
        "selected_fusion": fus_sel,
        "gated_gnn_vs_causal_lgbm_full": cmp(g, b),
        "gated_gnn_vs_causal_lgbm_s2_matched": cmp(g, b2),
        "fusion_vs_causal_lgbm_full": cmp(f, b),
        "fusion_vs_causal_lgbm_s2_matched": cmp(f, b2),
        "winning_reproduced_gnn_vs_causal_lgbm_full": cmp(win_metrics, b),
    }
    R["elapsed_seconds"] = round(time.time() - t0, 2)
    OUT.write_text(json.dumps(R, indent=2, default=float))
    np.savez(RESULTS / "sffsd_gated_gnn_residual_preds.npz", p_lgbm=p2, p_lgbm_s2=p2s2, p_win=p_win,
             p_frozen=p_fr, p_finetune=p_ft, p_fusion=fusion_models[fus_sel][2], labels=labels)
    log("VERDICT", json.dumps(R["verdict"], indent=1))
    log(f"saved {OUT} in {R['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
