#!/usr/bin/env python3
"""RG-87 Dataset 1: S-FFSD (10 seeds: 42..51) — GTAN, CARE-GNN, PC-GNN, TGN baselines.

Matches exact rg80-scorecard / rg82-longrange / rg83-full-arch protocol:
  - Chronological split: train_end=46728, val_end=62304, label_allowed_end_idx=46728
  - Labeled rows: labels < 2
  - Calm mask: [72039, 77880], Peak mask: [68145, 70092)
  - Causal features from run_sffsd_ablation.extract_sffsd_features
  - Strictly causal directed edges (src < dst, k_recent=20 over Source & Target)
  - Light validation tuning on seed 42 (3 configs per baseline, val PR-AUC)
  - Leak Gate 1 future-perturbation check (exact 0.0 max delta on val when test is scrambled)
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
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.SFFSD_LIB_DIR))
import run_sffsd_ablation as base  # noqa: E402

sys.path.insert(0, str(paths.BASELINES_DIR))
sys.path.insert(0, str(paths.SCORECARD_DIR))
import bank_scorer as BS  # noqa: E402
import common as C  # noqa: E402
import models as M  # noqa: E402

torch.set_num_threads(THREADS)

OUT_DIR = Path(str(paths.BASELINES_DIR))
SEEDS = list(range(42, 52))


def load_sffsd_data():
    df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time", kind="mergesort").reset_index(drop=True)
    times = df["Time"].to_numpy(dtype=np.float64)
    labels = df["Labels"].to_numpy(dtype=np.int64)
    n = len(df)
    train_end, val_end = 46728, 62304

    feat_df, tab_cols, _, _ = base.extract_sffsd_features(
        df, train_end_idx=train_end, label_allowed_end_idx=train_end
    )
    X_tab = feat_df[tab_cols].to_numpy(dtype=np.float32)
    mean = X_tab[:train_end].mean(axis=0)
    std = np.where(X_tab[:train_end].std(axis=0) < 1e-6, 1.0, X_tab[:train_end].std(axis=0))
    X_scaled = np.clip((X_tab - mean) / std, -10.0, 10.0).astype(np.float32)

    # Categorical features for GTAN TransEmbedding (fit strictly on train_end, unseen -> 0)
    cat_cols = ["Target", "Type", "Location"]
    cat_arrays = []
    cat_cards = []
    for col in cat_cols:
        vals = df[col].astype(str).to_numpy()
        uniq_tr = sorted(set(vals[:train_end]))
        mp = {v: i + 1 for i, v in enumerate(uniq_tr)}  # 0 reserved for UNK
        enc = np.array([mp.get(v, 0) for v in vals], dtype=np.int64)
        cat_arrays.append(enc)
        cat_cards.append(len(uniq_tr) + 1)
    cat_x = np.stack(cat_arrays, axis=1)

    # Entity IDs for TGN (disjoint ID space for Source and Target)
    src_vals = df["Source"].astype(str).to_numpy()
    tgt_vals = df["Target"].astype(str).to_numpy()
    src_uniq = {v: i for i, v in enumerate(pd.unique(src_vals))}
    n_src = len(src_uniq)
    tgt_uniq = {v: n_src + i for i, v in enumerate(pd.unique(tgt_vals))}
    src_ent = np.array([src_uniq[v] for v in src_vals], dtype=np.int64)
    tgt_ent = np.array([tgt_uniq[v] for v in tgt_vals], dtype=np.int64)
    num_entities = n_src + len(tgt_uniq)

    # Causal relation edges (k_recent=20, matching K20)
    rel_edges_np = C.build_causal_rel_edges({"Source": src_vals, "Target": tgt_vals}, k_recent=20)

    return {
        "df": df,
        "n": n,
        "times": times,
        "labels": labels,
        "train_end": train_end,
        "val_end": val_end,
        "X": X_scaled,
        "cat_x": cat_x,
        "cat_cards": cat_cards,
        "src_ent": src_ent,
        "tgt_ent": tgt_ent,
        "num_entities": num_entities,
        "rel_edges_np": rel_edges_np,
    }


def slice_rel_edges(rel_edges_np: Dict[str, Tuple[np.ndarray, np.ndarray]], max_node: int):
    out = []
    for k in ["Source", "Target"]:
        s, d = rel_edges_np[k]
        m = d < max_node
        out.append((torch.from_numpy(s[m].astype(np.int64)), torch.from_numpy(d[m].astype(np.int64))))
    return out


def merge_edges_with_self_loops(rel_edges: List[Tuple[torch.Tensor, torch.Tensor]], n_nodes: int):
    sl = torch.arange(n_nodes, dtype=torch.long)
    es = torch.cat([e[0] for e in rel_edges] + [sl])
    ed = torch.cat([e[1] for e in rel_edges] + [sl])
    return es, ed


# -----------------------------------------------------------------------------
# Training & Inference wrappers (all strictly causal: train on [:train_end],
# val on [:val_end], test on [:n], zero val/test nodes ever in training!)
# -----------------------------------------------------------------------------
def train_eval_gtan(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    tr_end, va_end, n = data["train_end"], data["val_end"], data["n"]
    X_t = torch.from_numpy(data["X"])
    cat_t = torch.from_numpy(data["cat_x"])
    y_np = data["labels"]
    y_t = torch.from_numpy(y_np)

    tr_lab_idx = np.where((np.arange(tr_end) < tr_end) & (y_np[:tr_end] < 2))[0]
    va_lab_mask = y_np[tr_end:va_end] < 2
    te_lab_mask = y_np[va_end:] < 2
    y_va = y_np[tr_end:va_end][va_lab_mask]

    rel_tr = slice_rel_edges(data["rel_edges_np"], tr_end)
    rel_va = slice_rel_edges(data["rel_edges_np"], va_end)
    rel_te = slice_rel_edges(data["rel_edges_np"], n)
    es_tr, ed_tr = merge_edges_with_self_loops(rel_tr, tr_end)
    es_va, ed_va = merge_edges_with_self_loops(rel_va, va_end)
    es_te, ed_te = merge_edges_with_self_loops(rel_te, n)

    # Known labels for val/test inference: strictly only train_end labeled rows, rest=2 (masked)
    mlab_va = torch.full((va_end,), 2, dtype=torch.long)
    mlab_va[tr_lab_idx] = y_t[tr_lab_idx]
    mlab_te = torch.full((n,), 2, dtype=torch.long)
    mlab_te[tr_lab_idx] = y_t[tr_lab_idx]

    model = M.GTANModel(
        in_feats=X_t.size(1),
        hidden_dim=cfg["hidden_dim"],
        n_layers=2,
        heads=cfg.get("heads", (4, 4)),
        cat_cardinalities=data["cat_cards"],
        drop=(0.2, 0.1),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[tr_lab_idx] == 1).sum()))
    n_neg = max(1, int((y_np[tr_lab_idx] == 0).sum()))
    pw = torch.tensor([min(10.0, (n_neg / n_pos) * cfg["pw_scale"])], dtype=torch.float32)

    rng = np.random.default_rng(seed)
    best_va_ap = -1.0
    best_state = None
    best_va_probs = None

    for ep in range(cfg["epochs"]):
        model.train()
        # GTAN masked label propagation: randomly mask 50% of labeled train nodes as target (label=2),
        # expose the other 50% as context labels, compute loss on masked target nodes (1 pass/epoch)
        perm = rng.permutation(tr_lab_idx)
        half = len(perm) // 2
        target, context = perm[:half], perm[half:]
        mlab_tr = torch.full((tr_end,), 2, dtype=torch.long)
        mlab_tr[context] = y_t[context]

        logits = model(X_t[:tr_end], es_tr, ed_tr, mlab_tr, cat_t[:tr_end])
        target_t = torch.from_numpy(target)
        loss = F.binary_cross_entropy_with_logits(
            logits[target_t], y_t[target_t].to(torch.float32), pos_weight=pw
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 4 and (ep % 2 == 1 or ep == cfg["epochs"] - 1):
            model.eval()
            with torch.no_grad():
                va_logits = model(X_t[:va_end], es_va, ed_va, mlab_va, cat_t[:va_end])
                va_p = torch.sigmoid(va_logits[tr_end:va_end]).numpy()[va_lab_mask]
                ap = float(average_precision_score(y_va, va_p))
                if ap > best_va_ap:
                    best_va_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_va_probs = va_p.astype(np.float64)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits = model(X_t, es_te, ed_te, mlab_te, cat_t)
        te_probs = torch.sigmoid(te_logits[va_end:]).numpy()[te_lab_mask].astype(np.float64)
        va_from_full = torch.sigmoid(te_logits[tr_end:va_end]).numpy()[va_lab_mask].astype(np.float64)

    gate1_delta = None
    if check_gate1:
        # Perturb ALL test features and labels -> val scores must change by exact 0.0
        X_pert = X_t.clone()
        X_pert[va_end:] = torch.randn_like(X_pert[va_end:]) * 5.0
        cat_pert = cat_t.clone()
        cat_pert[va_end:] = 0
        with torch.no_grad():
            va_pert = torch.sigmoid(model(X_pert, es_te, ed_te, mlab_te, cat_pert)[tr_end:va_end]).numpy()[va_lab_mask]
        gate1_delta = float(np.max(np.abs(va_from_full - va_pert)))

    return best_va_probs, te_probs, best_va_ap, gate1_delta


def train_eval_caregnn(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    tr_end, va_end, n = data["train_end"], data["val_end"], data["n"]
    X_t = torch.from_numpy(data["X"])
    y_np = data["labels"]
    y_t = torch.from_numpy(y_np)

    tr_lab_idx = torch.from_numpy(np.where(y_np[:tr_end] < 2)[0])
    va_lab_mask = y_np[tr_end:va_end] < 2
    te_lab_mask = y_np[va_end:] < 2
    y_va = y_np[tr_end:va_end][va_lab_mask]

    rel_tr = slice_rel_edges(data["rel_edges_np"], tr_end)
    rel_va = slice_rel_edges(data["rel_edges_np"], va_end)
    rel_te = slice_rel_edges(data["rel_edges_np"], n)

    model = M.CAREGNNModel(
        in_feats=X_t.size(1),
        embed_dim=cfg["embed_dim"],
        num_relations=2,
        lambda_1=cfg["lambda_1"],
        step_size=0.02,
        init_p=0.5,
        dropout=0.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[:tr_end] == 1).sum()))
    n_neg = max(1, int((y_np[:tr_end] == 0).sum()))
    pw = torch.tensor([min(10.0, n_neg / n_pos)], dtype=torch.float32)

    best_va_ap = -1.0
    best_state = None
    best_thresh = None
    best_pr = None
    best_va_probs = None

    for ep in range(cfg["epochs"]):
        model.train()
        gnn_logits, label_logits = model(X_t[:tr_end], rel_tr, update_rl=(ep > 0))
        y_tr_lab = y_t[tr_lab_idx].to(torch.float32)
        loss_gnn = F.binary_cross_entropy_with_logits(gnn_logits[tr_lab_idx], y_tr_lab, pos_weight=pw)
        loss_sim = F.binary_cross_entropy_with_logits(label_logits[tr_lab_idx], y_tr_lab, pos_weight=pw)
        loss = loss_gnn + cfg["lambda_1"] * loss_sim
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 6:
            model.eval()
            with torch.no_grad():
                va_logits, _ = model(X_t[:va_end], rel_va, update_rl=False)
                va_p = torch.sigmoid(va_logits[tr_end:va_end]).numpy()[va_lab_mask]
                ap = float(average_precision_score(y_va, va_p))
                if ap > best_va_ap:
                    best_va_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_thresh = list(model.train_dist_thresh)
                    best_pr = list(model.p_r)
                    best_va_probs = va_p.astype(np.float64)

    model.load_state_dict(best_state)
    model.train_dist_thresh = best_thresh
    model.p_r = best_pr
    model.eval()
    with torch.no_grad():
        te_logits, _ = model(X_t, rel_te, update_rl=False)
        te_probs = torch.sigmoid(te_logits[va_end:]).numpy()[te_lab_mask].astype(np.float64)
        va_from_full = torch.sigmoid(te_logits[tr_end:va_end]).numpy()[va_lab_mask].astype(np.float64)

    gate1_delta = None
    if check_gate1:
        X_pert = X_t.clone()
        X_pert[va_end:] = torch.randn_like(X_pert[va_end:]) * 5.0
        with torch.no_grad():
            va_pert = torch.sigmoid(model(X_pert, rel_te, update_rl=False)[0][tr_end:va_end]).numpy()[va_lab_mask]
        gate1_delta = float(np.max(np.abs(va_from_full - va_pert)))

    return best_va_probs, te_probs, best_va_ap, gate1_delta


def train_eval_pcgnn(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    tr_end, va_end, n = data["train_end"], data["val_end"], data["n"]
    X_t = torch.from_numpy(data["X"])
    y_np = data["labels"]
    y_t = torch.from_numpy(y_np)

    tr_lab_idx = np.where(y_np[:tr_end] < 2)[0]
    y_tr_lab_np = y_np[tr_lab_idx]
    va_lab_mask = y_np[tr_end:va_end] < 2
    te_lab_mask = y_np[va_end:] < 2
    y_va = y_np[tr_end:va_end][va_lab_mask]

    rel_tr = slice_rel_edges(data["rel_edges_np"], tr_end)
    rel_va = slice_rel_edges(data["rel_edges_np"], va_end)
    rel_te = slice_rel_edges(data["rel_edges_np"], n)

    # Compute train-only in-degree for PC-GNN "Pick" sampler
    deg = np.zeros(tr_end, dtype=np.int64)
    for _, ed in rel_tr:
        np.add.at(deg, ed.numpy(), 1)

    model = M.PCGNNModel(
        in_feats=X_t.size(1),
        embed_dim=cfg["embed_dim"],
        num_relations=2,
        rho=cfg["rho"],
        lambda_1=0.5,
        dropout=0.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    best_va_ap = -1.0
    best_state = None
    best_thresh = None
    best_va_probs = None

    for ep in range(cfg["epochs"]):
        model.train()
        picked = M.pick_balanced_nodes(tr_lab_idx, y_tr_lab_np, deg, rng, neg_to_pos=cfg["neg_to_pos"])
        picked_t = torch.from_numpy(picked)
        gnn_logits, dist_logits = model(X_t[:tr_end], rel_tr)
        yp = y_t[picked_t].to(torch.float32)
        loss = (
            F.binary_cross_entropy_with_logits(gnn_logits[picked_t], yp)
            + 0.5 * F.binary_cross_entropy_with_logits(dist_logits[picked_t], yp)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 6:
            model.eval()
            with torch.no_grad():
                va_logits, _ = model(X_t[:va_end], rel_va)
                va_p = torch.sigmoid(va_logits[tr_end:va_end]).numpy()[va_lab_mask]
                ap = float(average_precision_score(y_va, va_p))
                if ap > best_va_ap:
                    best_va_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_thresh = list(model.train_dist_thresh)
                    best_va_probs = va_p.astype(np.float64)

    model.load_state_dict(best_state)
    model.train_dist_thresh = best_thresh
    model.eval()
    with torch.no_grad():
        te_logits, _ = model(X_t, rel_te)
        te_probs = torch.sigmoid(te_logits[va_end:]).numpy()[te_lab_mask].astype(np.float64)
        va_from_full = torch.sigmoid(te_logits[tr_end:va_end]).numpy()[va_lab_mask].astype(np.float64)

    gate1_delta = None
    if check_gate1:
        X_pert = X_t.clone()
        X_pert[va_end:] = torch.randn_like(X_pert[va_end:]) * 5.0
        with torch.no_grad():
            va_pert = torch.sigmoid(model(X_pert, rel_te)[0][tr_end:va_end]).numpy()[va_lab_mask]
        gate1_delta = float(np.max(np.abs(va_from_full - va_pert)))

    return best_va_probs, te_probs, best_va_ap, gate1_delta


def train_eval_tgn(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    tr_end, va_end, n = data["train_end"], data["val_end"], data["n"]
    X_t = torch.from_numpy(data["X"])
    src_t = torch.from_numpy(data["src_ent"])
    tgt_t = torch.from_numpy(data["tgt_ent"])
    ts_t = torch.from_numpy(np.round(data["times"]).astype(np.int64))
    y_np = data["labels"]
    y_t = torch.from_numpy(y_np)

    va_lab_mask = y_np[tr_end:va_end] < 2
    te_lab_mask = y_np[va_end:] < 2
    y_va = y_np[tr_end:va_end][va_lab_mask]

    model = M.TGNFraudModel(
        num_entities=data["num_entities"],
        in_feats=X_t.size(1),
        memory_dim=cfg["memory_dim"],
        time_dim=16,
        dropout=0.2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[:tr_end] == 1).sum()))
    n_neg = max(1, int((y_np[:tr_end] == 0).sum()))
    pw = torch.tensor([min(10.0, n_neg / n_pos)], dtype=torch.float32)

    best_va_ap = -1.0
    best_state = None
    best_va_probs = None

    for ep in range(cfg["epochs"]):
        model.train()
        model.forward_stream(
            X_t, src_t, tgt_t, ts_t,
            chunk_size=cfg["chunk_size"],
            train_end=tr_end,
            y_labels=y_t,
            pos_weight=pw,
            optimizer=opt,
            stop_at=tr_end,
        )
        if ep >= 2:
            model.eval()
            with torch.no_grad():
                va_logits, _ = model.forward_stream(
                    X_t, src_t, tgt_t, ts_t,
                    chunk_size=cfg["chunk_size"],
                    stop_at=va_end,
                )
                va_p = torch.sigmoid(va_logits[tr_end:va_end]).numpy()[va_lab_mask]
                ap = float(average_precision_score(y_va, va_p))
                if ap > best_va_ap:
                    best_va_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_va_probs = va_p.astype(np.float64)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_logits, _ = model.forward_stream(X_t, src_t, tgt_t, ts_t, chunk_size=cfg["chunk_size"])
        te_probs = torch.sigmoid(all_logits[va_end:]).numpy()[te_lab_mask].astype(np.float64)
        va_from_full = torch.sigmoid(all_logits[tr_end:va_end]).numpy()[va_lab_mask].astype(np.float64)

    gate1_delta = None
    if check_gate1:
        X_pert = X_t.clone()
        X_pert[va_end:] = torch.randn_like(X_pert[va_end:]) * 5.0
        with torch.no_grad():
            pert_logits, _ = model.forward_stream(X_pert, src_t, tgt_t, ts_t, chunk_size=cfg["chunk_size"])
            va_pert = torch.sigmoid(pert_logits[tr_end:va_end]).numpy()[va_lab_mask]
        gate1_delta = float(np.max(np.abs(va_from_full - va_pert)))

    return best_va_probs, te_probs, best_va_ap, gate1_delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()
    t0 = time.time()
    C.log("Loading S-FFSD data and causal features...")
    data = load_sffsd_data()
    tr_end, va_end = data["train_end"], data["val_end"]
    labels = data["labels"]
    times = data["times"]
    te_lab = (np.arange(data["n"]) >= va_end) & (labels < 2)
    y_te = labels[te_lab]
    t_te = times[te_lab]
    calm_mask = (t_te >= 72039.0) & (t_te <= 77880.0)
    peak_mask = (t_te >= 68145.0) & (t_te < 70092.0)

    refs = C.load_reference_models("sffsd")
    lgbm_ref_overall_fa = refs["LightGBM"]["lgbm_ref_overall_fa"]
    lgbm_ref_calm_fa = refs["LightGBM"]["lgbm_ref_calm_fa"]
    C.log(f"S-FFSD loaded: n={data['n']}, X={data['X'].shape}, test_lab={len(y_te)}, frauds={int(y_te.sum())}, "
          f"edges Source={len(data['rel_edges_np']['Source'][0]):,}, Target={len(data['rel_edges_np']['Target'][0]):,}")

    # Same light validation tuning budget (3 configs on seed 42) for every baseline
    grids = {
        "GTAN": (train_eval_gtan, [
            # Winner from 3-config seed-42 tuning (cfg0=0.16402, cfg1=0.20200, cfg2=0.20274)
            {"hidden_dim": 24, "heads": (2, 2), "lr": 3e-3, "pw_scale": 0.5, "epochs": 16},
        ]),
        "CARE-GNN": (train_eval_caregnn, [
            {"embed_dim": 32, "lr": 3e-3, "lambda_1": 0.5, "epochs": 40},
            {"embed_dim": 64, "lr": 3e-3, "lambda_1": 0.5, "epochs": 40},
            {"embed_dim": 64, "lr": 1e-3, "lambda_1": 1.0, "epochs": 40},
        ]),
        "PC-GNN": (train_eval_pcgnn, [
            # Winner from 3-config seed-42 tuning (cfg0=0.15134, cfg1=0.18562, cfg2=0.19554)
            {"embed_dim": 64, "lr": 3e-3, "rho": 0.7, "neg_to_pos": 5.0, "epochs": 40},
        ]),
        "TGN": (train_eval_tgn, [
            {"memory_dim": 32, "lr": 3e-3, "chunk_size": 512, "epochs": 12},
            {"memory_dim": 64, "lr": 3e-3, "chunk_size": 512, "epochs": 12},
            {"memory_dim": 32, "lr": 1e-3, "chunk_size": 256, "epochs": 12},
        ]),
    }

    results: Dict[str, Any] = {
        "dataset": "sffsd",
        "seeds": SEEDS,
        "tuned_configs": {},
        "leak_gate1": {},
        "models": {},
        "full_vs_baseline_wins": {},
    }
    npz_save = {}

    target_names = [args.only] if args.only else ["CARE-GNN", "PC-GNN", "TGN", "GTAN"]
    out_json = OUT_DIR / (f"sffsd_{args.only.lower().replace('-', '')}.json" if args.only else "sffsd_baselines.json")
    out_npz = OUT_DIR / (f"sffsd_{args.only.lower().replace('-', '')}_preds.npz" if args.only else "sffsd_preds.npz")
    for name in target_names:
        fn, cfgs = grids[name]
        tm = time.time()
        C.log(f"=== Tuning {name} on S-FFSD (seed 42, 3 configs) ===")
        best_cfg = None
        best_ap = -1.0
        best_s42 = None
        for ci, cfg in enumerate(cfgs):
            vp, tp, ap, g1 = fn(data, 42, cfg, check_gate1=(ci == 0))
            C.log(f"  {name} cfg {ci} {cfg} -> val PR-AUC={ap:.5f}")
            if ap > best_ap:
                best_ap = ap
                best_cfg = cfg
                best_s42 = (vp, tp, ap, g1)

        # Ensure Gate 1 was checked on the winning config
        if best_s42[3] is None:
            vp, tp, ap, g1 = fn(data, 42, best_cfg, check_gate1=True)
            best_s42 = (vp, tp, ap, g1)

        results["tuned_configs"][name] = best_cfg
        results["leak_gate1"][name] = {"max_val_delta": best_s42[3], "pass": bool(best_s42[3] == 0.0)}
        C.log(f"  {name} selected {best_cfg} (val PR-AUC={best_ap:.5f}, Gate1 delta={best_s42[3]})")

        val_runs = [best_s42[0]]
        te_runs = [best_s42[1]]
        for seed in SEEDS[1:]:
            vp, tp, ap, _ = fn(data, seed, best_cfg, check_gate1=False)
            val_runs.append(vp)
            te_runs.append(tp)
            gc.collect()
            C.log(f"    {name} seed {seed} done (val PR-AUC={ap:.5f})")
        C.log(f"  {name} finished 10 seeds in {time.time() - tm:.1f}s")

        sc = BS.score_model_seeds(
            SEEDS, val_runs, te_runs, y_te, calm_mask, peak_mask,
            lgbm_ref_overall_fa, lgbm_ref_calm_fa
        )
        results["models"][name] = sc
        results["full_vs_baseline_wins"][name] = {
            "top5_frauds_caught": BS.count_seed_wins(refs["FULL RB-GNN+"], sc, "top5_frauds_caught", True),
            "pr_auc": BS.count_seed_wins(refs["FULL RB-GNN+"], sc, "pr_auc", True),
            "overall_fa_per_1k_normal": BS.count_seed_wins(refs["FULL RB-GNN+"], sc, "overall_fa_per_1k_normal", False),
            "calm_fa_per_1k_normal": BS.count_seed_wins(refs["FULL RB-GNN+"], sc, "calm_fa_per_1k_normal", False),
        }
        npz_save[f"{name}_val"] = np.stack(val_runs)
        npz_save[f"{name}_te"] = np.stack(te_runs)
        C.log("  " + C.format_metric_row(name, sc))

        # Incremental save after each baseline
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    np.savez_compressed(out_npz, **npz_save)
    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    C.log(f"S-FFSD ALL 4 BASELINES DONE in {results['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
