#!/usr/bin/env python3
"""RG-87 Dataset 2: IEEE-CIS (3 seeds: 42, 43, 44) — GTAN, CARE-GNN, PC-GNN, TGN baselines.

Matches exact rg80-scorecard / rg82-longrange / rg83-full-arch protocol:
  - Chronological split:
      Train:   [0, 413378)
      Val ES:  [413378, 457668)   (early stopping & light validation tuning)
      Val Cal: [457668, 501959)   (bank_scorer val95 threshold)
      Test:    [501959, 590540)   (88,581 rows, 3,083 frauds)
  - Features: D_30d_no_v (x_base_no_v + group_b + group_c_30d; exact same leak-free 30d-delayed
    causal features as LightGBM and FULL RB-GNN+, standardized strictly on Train)
  - Strictly causal windowed multi-relation graphs (WIN=32768, k_recent=5 over uid, card1,
    device, p_email, address; edges src < dst)
  - GTAN label propagation strictly obeys 30-day label delay (only train nodes u < TR_END with
    times[u] <= times[win_start] - 30d expose labels; all window target nodes masked to 2)
  - Light validation tuning on seed 42 (2-3 configs per baseline, Val ES PR-AUC)
  - Leak Gate 1 future-perturbation check (exact 0.0 max delta on Val Cal when Test is scrambled)
  - Unified bank_scorer.py scoring + seed win/tie/loss vs FULL RB-GNN+
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

THREADS = int(os.environ.get("TORCH_NUM_THREADS", "4"))
os.environ["TORCH_NUM_THREADS"] = str(THREADS)
os.environ["OMP_NUM_THREADS"] = str(THREADS)

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(paths.BASELINES_DIR))
sys.path.insert(0, str(paths.SCORECARD_DIR))

import bank_scorer as BS  # noqa: E402
import common as C  # noqa: E402
import models as M  # noqa: E402

torch.set_num_threads(THREADS)

OUT_DIR = Path(str(paths.BASELINES_DIR))
CACHE = Path(str(paths.IEEE_CACHE))
SEEDS = [42, 43, 44]
ENTITY_ORDER = ["uid", "card1", "device", "p_email", "address"]
WIN = 32768
K_RECENT = 5
DAY = 86400.0


def load_ieee_data():
    sp = np.load(CACHE / "split_arrays.npz")
    y = sp["y"].astype(np.int64)
    times = sp["times"].astype(np.float64)
    n = len(y)
    tr_end = int(np.where(sp["train"])[0][-1]) + 1
    es_s, es_e = int(np.where(sp["val_es"])[0][0]), int(np.where(sp["val_es"])[0][-1]) + 1
    cal_s, cal_e = int(np.where(sp["val_cal"])[0][0]), int(np.where(sp["val_cal"])[0][-1]) + 1
    te_s, te_e = int(np.where(sp["test"])[0][0]), int(np.where(sp["test"])[0][-1]) + 1

    # Load D_30d_no_v (same causal 30d-delayed features as LightGBM & FULL RB-GNN+)
    xb = np.load(CACHE / "x_base_no_v.npy")
    gb = np.load(CACHE / "group_b.npy")
    gc30 = np.load(CACHE / "group_c_30d.npy")
    X_raw = np.concatenate([xb, gb, gc30], axis=1).astype(np.float32)
    del xb, gb, gc30
    gc.collect()

    x_fit = X_raw[:tr_end]
    mean = np.nanmean(x_fit, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.nanstd(x_fit, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
    X_clean = np.where(np.isfinite(X_raw), X_raw, mean)
    X_std = np.clip((X_clean - mean) / std, -10.0, 10.0).astype(np.float32)
    del X_raw, X_clean, x_fit
    gc.collect()

    z_ent = np.load(CACHE / "ieee_entities.npz", allow_pickle=True)
    ents = [np.asarray(z_ent[c]).astype(str) for c in ENTITY_ORDER]

    # TGN entity IDs: disjoint space for card1 (ents[1]) and uid (ents[0])
    c1_uniq = {v: i for i, v in enumerate(np.unique(ents[1]))}
    n_c1 = len(c1_uniq)
    u_uniq = {v: n_c1 + i for i, v in enumerate(np.unique(ents[0]))}
    src_ent = np.array([c1_uniq[v] for v in ents[1]], dtype=np.int64)
    dst_ent = np.array([u_uniq[v] for v in ents[0]], dtype=np.int64)
    num_entities = n_c1 + len(u_uniq)

    return {
        "n": n, "y": y, "times": times,
        "tr_end": tr_end, "es_s": es_s, "es_e": es_e,
        "cal_s": cal_s, "cal_e": cal_e, "te_s": te_s, "te_e": te_e,
        "X": X_std, "ents": ents,
        "src_ent": src_ent, "dst_ent": dst_ent, "num_entities": num_entities,
    }


def build_ieee_causal_windows(ents: List[np.ndarray], ranges: List[Tuple[int, int]], k_recent: int = K_RECENT):
    """Build strictly causal compact multi-relation windows over chronological ranges.
    Each window stores:
      - global_nodes: int32 array of [ctx_nodes..., win_nodes...]
      - n_ctx: number of past context nodes
      - win_s, win_e: global window bounds
      - rel_edges: list of 5 tuples (local_src int64, local_dst int64) with src < dst
    """
    hists: List[Dict[str, List[int]]] = [{} for _ in range(len(ents))]
    all_wins = []
    for a, b in ranges:
        for s in range(a, b, WIN):
            e = min(b, s + WIN)
            # Collect raw global edges for each relation
            raw_rel = []
            ctx_set = set()
            for r, arr in enumerate(ents):
                h = hists[r]
                srcs, dsts = [], []
                for i in range(s, e):
                    v = arr[i]
                    if v == "" or v == "nan" or v == "None" or v == "-1":
                        continue
                    prev = h.get(v)
                    if prev is not None:
                        for u in prev:
                            srcs.append(u)
                            dsts.append(i)
                            if u < s:
                                ctx_set.add(u)
                        if len(prev) >= k_recent:
                            prev.pop(0)
                        prev.append(i)
                    else:
                        h[v] = [i]
                raw_rel.append((np.asarray(srcs, dtype=np.int32), np.asarray(dsts, dtype=np.int32)))

            ctx_nodes = np.array(sorted(ctx_set), dtype=np.int32)
            n_ctx = len(ctx_nodes)
            win_nodes = np.arange(s, e, dtype=np.int32)
            global_nodes = np.concatenate([ctx_nodes, win_nodes])
            # Map global -> local index via searchsorted (global_nodes is strictly sorted!)
            rel_edges = []
            for srcs, dsts in raw_rel:
                if len(srcs) > 0:
                    ls = np.searchsorted(global_nodes, srcs).astype(np.int64)
                    ld = np.searchsorted(global_nodes, dsts).astype(np.int64)
                    rel_edges.append((torch.from_numpy(ls), torch.from_numpy(ld)))
                else:
                    rel_edges.append((torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long)))

            all_wins.append({
                "global_nodes": global_nodes,
                "n_ctx": n_ctx,
                "win_s": s,
                "win_e": e,
                "rel_edges": rel_edges,
            })
    return all_wins


def _gtan_win_inputs(w, X_np, y_np, times_np, tr_end, is_train: bool, rng=None):
    gn = w["global_nodes"]
    n_tot = len(gn)
    n_ctx = w["n_ctx"]
    xw = torch.from_numpy(X_np[gn])
    sl = torch.arange(n_tot, dtype=torch.long)
    es = torch.cat([e[0] for e in w["rel_edges"]] + [sl])
    ed = torch.cat([e[1] for e in w["rel_edges"]] + [sl])

    # Strictly 30-day delayed label mask: only train nodes resolved >= 30d before win_s expose labels
    t_cut = times_np[w["win_s"]] - 30.0 * DAY
    mlab = torch.full((n_tot,), 2, dtype=torch.long)
    # Context nodes that are in train and resolved >= 30d before win_s
    if n_ctx > 0:
        ctx_g = gn[:n_ctx]
        ok = (ctx_g < tr_end) & (times_np[ctx_g] <= t_cut)
        if ok.any():
            mlab[:n_ctx][torch.from_numpy(ok)] = torch.from_numpy(y_np[ctx_g[ok]])
    return xw, es, ed, mlab


def train_eval_gtan_ieee(data, wins_tr, wins_es, wins_cal, wins_te, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    X_np, y_np, times_np, tr_end = data["X"], data["y"], data["times"], data["tr_end"]
    model = M.GTANModel(
        in_feats=X_np.shape[1],
        hidden_dim=cfg["hidden_dim"],
        n_layers=2,
        heads=(2, 2),
        cat_cardinalities=None,
        drop=(0.2, 0.1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[:tr_end] == 1).sum()))
    n_neg = max(1, int((y_np[:tr_end] == 0).sum()))
    pw = torch.tensor([min(15.0, (n_neg / n_pos) * cfg["pw_scale"])], dtype=torch.float32)

    def score_wins(ws, X_src=X_np):
        model.eval()
        preds = []
        with torch.no_grad():
            for w in ws:
                xw, es, ed, mlab = _gtan_win_inputs(w, X_src, y_np, times_np, tr_end, False)
                lg = model(xw, es, ed, mlab)
                preds.append(torch.sigmoid(lg[w["n_ctx"]:]).numpy())
        return np.concatenate(preds).astype(np.float64)

    y_es = y_np[data["es_s"]:data["es_e"]]
    best_ap = -1.0
    best_state = None
    for ep in range(cfg["epochs"]):
        model.train()
        for w in wins_tr:
            xw, es, ed, mlab = _gtan_win_inputs(w, X_np, y_np, times_np, tr_end, True)
            lg = model(xw, es, ed, mlab)[w["n_ctx"]:]
            yw = torch.from_numpy(y_np[w["win_s"]:w["win_e"]]).to(torch.float32)
            loss = F.binary_cross_entropy_with_logits(lg, yw, pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if ep >= 2:
            p_es = score_wins(wins_es)
            ap = float(average_precision_score(y_es, p_es))
            if ap > best_ap:
                best_ap = ap
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    p_cal = score_wins(wins_cal)
    p_te = score_wins(wins_te)

    gate1 = None
    if check_gate1:
        X_pert = X_np.copy()
        X_pert[data["te_s"]:] = np.random.default_rng(999).normal(0, 5, size=X_pert[data["te_s"]:].shape).astype(np.float32)
        p_cal_pert = score_wins(wins_cal, X_src=X_pert)
        gate1 = float(np.max(np.abs(p_cal - p_cal_pert)))
        del X_pert
    return p_cal, p_te, best_ap, gate1


def train_eval_care_ieee(data, wins_tr, wins_es, wins_cal, wins_te, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    X_np, y_np, tr_end = data["X"], data["y"], data["tr_end"]
    model = M.CAREGNNModel(
        in_feats=X_np.shape[1],
        embed_dim=cfg["embed_dim"],
        num_relations=len(ENTITY_ORDER),
        lambda_1=cfg["lambda_1"],
        step_size=0.02,
        init_p=0.5,
        dropout=0.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[:tr_end] == 1).sum()))
    n_neg = max(1, int((y_np[:tr_end] == 0).sum()))
    pw = torch.tensor([min(15.0, n_neg / n_pos)], dtype=torch.float32)

    def score_wins(ws, X_src=X_np):
        model.eval()
        preds = []
        with torch.no_grad():
            for w in ws:
                xw = torch.from_numpy(X_src[w["global_nodes"]])
                lg, _ = model(xw, w["rel_edges"], update_rl=False)
                preds.append(torch.sigmoid(lg[w["n_ctx"]:]).numpy())
        return np.concatenate(preds).astype(np.float64)

    y_es = y_np[data["es_s"]:data["es_e"]]
    best_ap = -1.0
    best_state = None
    best_thresh = None
    best_pr = None

    for ep in range(cfg["epochs"]):
        model.train()
        for wi, w in enumerate(wins_tr):
            xw = torch.from_numpy(X_np[w["global_nodes"]])
            lg, lsim = model(xw, w["rel_edges"], update_rl=(ep > 0 and wi == len(wins_tr) - 1))
            nc = w["n_ctx"]
            yw = torch.from_numpy(y_np[w["win_s"]:w["win_e"]]).to(torch.float32)
            loss = (
                F.binary_cross_entropy_with_logits(lg[nc:], yw, pos_weight=pw)
                + cfg["lambda_1"] * F.binary_cross_entropy_with_logits(lsim[nc:], yw, pos_weight=pw)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if ep >= 2:
            p_es = score_wins(wins_es)
            ap = float(average_precision_score(y_es, p_es))
            if ap > best_ap:
                best_ap = ap
                best_state = copy.deepcopy(model.state_dict())
                best_thresh = list(model.train_dist_thresh)
                best_pr = list(model.p_r)

    model.load_state_dict(best_state)
    model.train_dist_thresh = best_thresh
    model.p_r = best_pr
    p_cal = score_wins(wins_cal)
    p_te = score_wins(wins_te)

    gate1 = None
    if check_gate1:
        X_pert = X_np.copy()
        X_pert[data["te_s"]:] = np.random.default_rng(999).normal(0, 5, size=X_pert[data["te_s"]:].shape).astype(np.float32)
        p_cal_pert = score_wins(wins_cal, X_src=X_pert)
        gate1 = float(np.max(np.abs(p_cal - p_cal_pert)))
        del X_pert
    return p_cal, p_te, best_ap, gate1


def train_eval_pcgnn_ieee(data, wins_tr, wins_es, wins_cal, wins_te, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    X_np, y_np = data["X"], data["y"]
    model = M.PCGNNModel(
        in_feats=X_np.shape[1],
        embed_dim=cfg["embed_dim"],
        num_relations=len(ENTITY_ORDER),
        rho=cfg["rho"],
        lambda_1=0.5,
        dropout=0.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    # Precompute per-window in-degree for PC-GNN "Pick" sampler
    win_degs = []
    for w in wins_tr:
        d = np.zeros(w["win_e"] - w["win_s"], dtype=np.int64)
        nc = w["n_ctx"]
        for _, ed in w["rel_edges"]:
            ed_np = ed.numpy()
            m = ed_np >= nc
            if m.any():
                np.add.at(d, ed_np[m] - nc, 1)
        win_degs.append(d)

    def score_wins(ws, X_src=X_np):
        model.eval()
        preds = []
        with torch.no_grad():
            for w in ws:
                xw = torch.from_numpy(X_src[w["global_nodes"]])
                lg, _ = model(xw, w["rel_edges"])
                preds.append(torch.sigmoid(lg[w["n_ctx"]:]).numpy())
        return np.concatenate(preds).astype(np.float64)

    y_es = y_np[data["es_s"]:data["es_e"]]
    best_ap = -1.0
    best_state = None
    best_thresh = None

    for ep in range(cfg["epochs"]):
        model.train()
        for wi, w in enumerate(wins_tr):
            xw = torch.from_numpy(X_np[w["global_nodes"]])
            nc = w["n_ctx"]
            yw_np = y_np[w["win_s"]:w["win_e"]]
            local_idx = np.arange(len(yw_np))
            picked = M.pick_balanced_nodes(local_idx, yw_np, win_degs[wi], rng, neg_to_pos=cfg["neg_to_pos"])
            picked_t = torch.from_numpy(picked)

            lg, ldist = model(xw, w["rel_edges"])
            yp = torch.from_numpy(yw_np[picked]).to(torch.float32)
            loss = (
                F.binary_cross_entropy_with_logits(lg[nc:][picked_t], yp)
                + 0.5 * F.binary_cross_entropy_with_logits(ldist[nc:][picked_t], yp)
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        if ep >= 2:
            p_es = score_wins(wins_es)
            ap = float(average_precision_score(y_es, p_es))
            if ap > best_ap:
                best_ap = ap
                best_state = copy.deepcopy(model.state_dict())
                best_thresh = list(model.train_dist_thresh)

    model.load_state_dict(best_state)
    model.train_dist_thresh = best_thresh
    p_cal = score_wins(wins_cal)
    p_te = score_wins(wins_te)

    gate1 = None
    if check_gate1:
        X_pert = X_np.copy()
        X_pert[data["te_s"]:] = np.random.default_rng(999).normal(0, 5, size=X_pert[data["te_s"]:].shape).astype(np.float32)
        p_cal_pert = score_wins(wins_cal, X_src=X_pert)
        gate1 = float(np.max(np.abs(p_cal - p_cal_pert)))
        del X_pert
    return p_cal, p_te, best_ap, gate1


def train_eval_tgn_ieee(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    tr_end = data["tr_end"]
    es_s, es_e = data["es_s"], data["es_e"]
    cal_s, cal_e = data["cal_s"], data["cal_e"]
    te_s, te_e = data["te_s"], data["te_e"]

    X_t = torch.from_numpy(data["X"])
    src_t = torch.from_numpy(data["src_ent"])
    dst_t = torch.from_numpy(data["dst_ent"])
    ts_t = torch.from_numpy(np.round(data["times"]).astype(np.int64))
    y_t = torch.from_numpy(data["y"])
    y_es = data["y"][es_s:es_e]

    model = M.TGNFraudModel(
        num_entities=data["num_entities"],
        in_feats=X_t.size(1),
        memory_dim=cfg["memory_dim"],
        time_dim=16,
        dropout=0.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((data["y"][:tr_end] == 1).sum()))
    n_neg = max(1, int((data["y"][:tr_end] == 0).sum()))
    pw = torch.tensor([min(15.0, n_neg / n_pos)], dtype=torch.float32)

    best_ap = -1.0
    best_state = None
    for ep in range(cfg["epochs"]):
        model.train()
        model.forward_stream(
            X_t, src_t, dst_t, ts_t,
            chunk_size=cfg["chunk_size"],
            train_end=tr_end,
            y_labels=y_t,
            pos_weight=pw,
            optimizer=opt,
            stop_at=tr_end,
        )
        if ep >= 1:
            model.eval()
            with torch.no_grad():
                lg, _ = model.forward_stream(X_t, src_t, dst_t, ts_t, chunk_size=cfg["chunk_size"], stop_at=es_e)
                p_es = torch.sigmoid(lg[es_s:es_e]).numpy()
                ap = float(average_precision_score(y_es, p_es))
                if ap > best_ap:
                    best_ap = ap
                    best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_lg, _ = model.forward_stream(X_t, src_t, dst_t, ts_t, chunk_size=cfg["chunk_size"])
        p_cal = torch.sigmoid(all_lg[cal_s:cal_e]).numpy().astype(np.float64)
        p_te = torch.sigmoid(all_lg[te_s:te_e]).numpy().astype(np.float64)

    gate1 = None
    if check_gate1:
        X_pert = X_t.clone()
        X_pert[te_s:] = torch.randn_like(X_pert[te_s:]) * 5.0
        with torch.no_grad():
            pert_lg, _ = model.forward_stream(X_pert, src_t, dst_t, ts_t, chunk_size=cfg["chunk_size"])
            p_cal_pert = torch.sigmoid(pert_lg[cal_s:cal_e]).numpy()
        gate1 = float(np.max(np.abs(p_cal - p_cal_pert)))
        del X_pert
    return p_cal, p_te, best_ap, gate1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="Run only one model: GTAN, CARE-GNN, PC-GNN, TGN")
    args = ap.parse_args()
    t0 = time.time()
    C.log("Loading IEEE-CIS D_30d_no_v causal features and entities...")
    data = load_ieee_data()
    y_te = data["y"][data["te_s"]:data["te_e"]]
    t_te = data["times"][data["te_s"]:data["te_e"]]
    calm_mask, peak_mask, _ = BS.make_chronological_regime_masks(y_te, t_te, n_bins=10, n_quiet_bins=2)

    refs = C.load_reference_models("ieee")
    # Note: on IEEE-CIS, FULL RB-GNN+ has alpha=0.0 on all 3 seeds -> identical to K20+Guard in rg83 REPORT.md
    full_ref = refs["K20 + Guard"]
    lgbm_ref_overall_fa = refs["LightGBM"]["lgbm_ref_overall_fa"]
    lgbm_ref_calm_fa = refs["LightGBM"]["lgbm_ref_calm_fa"]

    if args.only == "TGN":
        wins_tr = wins_es = wins_cal = wins_te = []
    else:
        C.log("Building IEEE-CIS strictly causal multi-relation windows (WIN=32768, K=5)...")
        tw = time.time()
        all_wins = build_ieee_causal_windows(
            data["ents"],
            [(0, data["tr_end"]), (data["es_s"], data["es_e"]), (data["cal_s"], data["cal_e"]), (data["te_s"], data["te_e"])],
            k_recent=K_RECENT,
        )
        wins_tr = [w for w in all_wins if w["win_e"] <= data["tr_end"]]
        wins_es = [w for w in all_wins if w["win_s"] >= data["es_s"] and w["win_e"] <= data["es_e"]]
        wins_cal = [w for w in all_wins if w["win_s"] >= data["cal_s"] and w["win_e"] <= data["cal_e"]]
        wins_te = [w for w in all_wins if w["win_s"] >= data["te_s"]]
        C.log(f"Built {len(all_wins)} windows in {time.time()-tw:.1f}s "
              f"(tr={len(wins_tr)}, es={len(wins_es)}, cal={len(wins_cal)}, te={len(wins_te)})")

    grids = {
        "GTAN": (train_eval_gtan_ieee, True, [
            {"hidden_dim": 16, "lr": 2e-3, "pw_scale": 0.5, "epochs": 8},
            {"hidden_dim": 24, "lr": 1e-3, "pw_scale": 0.5, "epochs": 8},
        ]),
        "CARE-GNN": (train_eval_care_ieee, True, [
            {"embed_dim": 64, "lr": 2e-3, "lambda_1": 0.5, "epochs": 12},
            {"embed_dim": 64, "lr": 1e-3, "lambda_1": 1.0, "epochs": 12},
        ]),
        "PC-GNN": (train_eval_pcgnn_ieee, True, [
            {"embed_dim": 64, "lr": 2e-3, "rho": 0.5, "neg_to_pos": 3.0, "epochs": 12},
            {"embed_dim": 64, "lr": 1e-3, "rho": 0.7, "neg_to_pos": 5.0, "epochs": 12},
        ]),
        "TGN": (train_eval_tgn_ieee, False, [
            {"memory_dim": 32, "lr": 2e-3, "chunk_size": 2048, "epochs": 6},
            {"memory_dim": 64, "lr": 1e-3, "chunk_size": 2048, "epochs": 6},
        ]),
    }

    results: Dict[str, Any] = {
        "dataset": "ieee_cis",
        "seeds": SEEDS,
        "tuned_configs": {},
        "leak_gate1": {},
        "models": {},
        "full_vs_baseline_wins": {},
    }
    npz_save = {}

    target_names = [args.only] if args.only else list(grids.keys())
    out_json = OUT_DIR / (f"ieee_{args.only.lower().replace('-', '')}.json" if args.only else "ieee_baselines.json")
    out_npz = OUT_DIR / (f"ieee_{args.only.lower().replace('-', '')}_preds.npz" if args.only else "ieee_preds.npz")
    for name in target_names:
        fn, uses_wins, cfgs = grids[name]
        tm = time.time()
        C.log(f"=== Tuning {name} on IEEE-CIS (seed 42, {len(cfgs)} configs) ===")
        best_cfg, best_ap, best_s42 = None, -1.0, None
        for ci, cfg in enumerate(cfgs):
            if uses_wins:
                pc, pt, ap, g1 = fn(data, wins_tr, wins_es, wins_cal, wins_te, 42, cfg, check_gate1=(ci == 0))
            else:
                pc, pt, ap, g1 = fn(data, 42, cfg, check_gate1=(ci == 0))
            C.log(f"  {name} cfg {ci} {cfg} -> Val_ES PR-AUC={ap:.5f}")
            if ap > best_ap:
                best_ap = ap
                best_cfg = cfg
                best_s42 = (pc, pt, ap, g1)

        if best_s42[3] is None:
            if uses_wins:
                pc, pt, ap, g1 = fn(data, wins_tr, wins_es, wins_cal, wins_te, 42, best_cfg, check_gate1=True)
            else:
                pc, pt, ap, g1 = fn(data, 42, best_cfg, check_gate1=True)
            best_s42 = (pc, pt, ap, g1)

        results["tuned_configs"][name] = best_cfg
        results["leak_gate1"][name] = {"max_val_delta": best_s42[3], "pass": bool(best_s42[3] == 0.0)}
        C.log(f"  {name} selected {best_cfg} (Val_ES PR-AUC={best_ap:.5f}, Gate1 delta={best_s42[3]})")

        cal_runs = [best_s42[0]]
        te_runs = [best_s42[1]]
        for seed in SEEDS[1:]:
            if uses_wins:
                pc, pt, ap, _ = fn(data, wins_tr, wins_es, wins_cal, wins_te, seed, best_cfg, check_gate1=False)
            else:
                pc, pt, ap, _ = fn(data, seed, best_cfg, check_gate1=False)
            cal_runs.append(pc)
            te_runs.append(pt)
        C.log(f"  {name} finished 3 seeds in {time.time() - tm:.1f}s")

        sc = BS.score_model_seeds(
            SEEDS, cal_runs, te_runs, y_te, calm_mask, peak_mask,
            lgbm_ref_overall_fa, lgbm_ref_calm_fa
        )
        results["models"][name] = sc
        results["full_vs_baseline_wins"][name] = {
            "top5_frauds_caught": BS.count_seed_wins(full_ref, sc, "top5_frauds_caught", True),
            "pr_auc": BS.count_seed_wins(full_ref, sc, "pr_auc", True),
            "overall_fa_per_1k_normal": BS.count_seed_wins(full_ref, sc, "overall_fa_per_1k_normal", False),
            "calm_fa_per_1k_normal": BS.count_seed_wins(full_ref, sc, "calm_fa_per_1k_normal", False),
        }
        npz_save[f"{name}_cal"] = np.stack(cal_runs)
        npz_save[f"{name}_te"] = np.stack(te_runs)
        C.log("  " + C.format_metric_row(name, sc))

        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    np.savez_compressed(out_npz, **npz_save)
    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    C.log(f"IEEE-CIS DONE in {results[elapsed_sec]}s!")


if __name__ == "__main__":
    main()
