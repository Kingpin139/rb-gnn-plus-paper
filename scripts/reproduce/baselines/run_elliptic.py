#!/usr/bin/env python3
"""RG-87 Dataset 3: Elliptic++ (5 seeds: 42..46) — GTAN, CARE-GNN, PC-GNN baselines.

Matches exact rg80-scorecard / rg83-full-arch protocol:
  - Chronological split: Train steps 1..29, Val steps 30..34, Test steps 35..49
  - Features: 171 C4 causal features from elliptic_cache.npz, StandardScaler fit on Train
  - Prefix causal graphs: Train (<=29), Val (<=34), Test (<=49)
  - GTAN label propagation obeys strict train-only rule (only Train labeled nodes expose labels,
    target nodes masked to 2 during training; all Val/Test nodes masked to 2)
  - Note on TGN: Elliptic++ nodes are one-time Bitcoin transactions (no recurring account IDs),
    so TGN's recurring-entity memory is structurally N/A; we note this clearly in the report.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import argparse
import copy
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
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(paths.BASELINES_DIR))
sys.path.insert(0, str(paths.SCORECARD_DIR))

import bank_scorer as BS  # noqa: E402
import common as C  # noqa: E402
import models as M  # noqa: E402

torch.set_num_threads(THREADS)

OUT_DIR = Path(str(paths.BASELINES_DIR))
CACHE = Path(str(paths.OUTPUT_DIR / 'elliptic_residual') + "/elliptic_cache.npz")
SEEDS = [42, 43, 44, 45, 46]


def load_elliptic_data():
    d = np.load(CACHE, allow_pickle=True)
    steps = d["steps"].astype(np.int32)
    y = d["y"].astype(np.int64)
    X = np.nan_to_num(d["X"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    src = d["src"].astype(np.int64)
    dst = d["dst"].astype(np.int64)
    rel = d["rel"].astype(np.int64)

    n = len(y)
    n29 = int((steps <= 29).sum())
    n34 = int((steps <= 34).sum())

    scaler = StandardScaler()
    scaler.fit(X[:n29])
    Xs = np.clip(scaler.transform(X), -10.0, 10.0).astype(np.float32)

    # Group edges by relation type (unique values in rel)
    rel_ids = sorted(set(rel.tolist()))
    rel_edges_np = {}
    for r in rel_ids:
        m = rel == r
        rel_edges_np[r] = (src[m], dst[m])

    return {
        "n": n, "n29": n29, "n34": n34,
        "steps": steps, "y": y, "X": Xs,
        "rel_ids": rel_ids, "rel_edges_np": rel_edges_np,
    }


def slice_prefix(rel_edges_np, rel_ids, max_node: int):
    out = []
    for r in rel_ids:
        s, d = rel_edges_np[r]
        m = (s < max_node) & (d < max_node)
        out.append((torch.from_numpy(s[m]), torch.from_numpy(d[m])))
    return out


def merge_with_sl(rel_edges, n_nodes: int):
    sl = torch.arange(n_nodes, dtype=torch.long)
    return torch.cat([e[0] for e in rel_edges] + [sl]), torch.cat([e[1] for e in rel_edges] + [sl])


def train_eval_gtan_ell(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    n, n29, n34 = data["n"], data["n29"], data["n34"]
    X_t = torch.from_numpy(data["X"])
    y_np = data["y"]
    y_t = torch.from_numpy(y_np)

    tr_lab_idx = np.where((np.arange(n29) < n29) & (y_np[:n29] >= 0))[0]
    va_lab_idx = np.where((np.arange(n34) >= n29) & (y_np[:n34] >= 0))[0]
    te_lab_idx = np.where((np.arange(n) >= n34) & (y_np >= 0))[0]
    y_va = y_np[va_lab_idx]

    rel_tr = slice_prefix(data["rel_edges_np"], data["rel_ids"], n29)
    rel_va = slice_prefix(data["rel_edges_np"], data["rel_ids"], n34)
    rel_te = slice_prefix(data["rel_edges_np"], data["rel_ids"], n)
    es_tr, ed_tr = merge_with_sl(rel_tr, n29)
    es_va, ed_va = merge_with_sl(rel_va, n34)
    es_te, ed_te = merge_with_sl(rel_te, n)

    mlab_va = torch.full((n34,), 2, dtype=torch.long)
    mlab_va[tr_lab_idx] = y_t[tr_lab_idx]
    mlab_te = torch.full((n,), 2, dtype=torch.long)
    mlab_te[tr_lab_idx] = y_t[tr_lab_idx]

    model = M.GTANModel(in_feats=X_t.size(1), hidden_dim=cfg["hidden_dim"], n_layers=2, heads=(2, 2), drop=(0.2, 0.1))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[tr_lab_idx] == 1).sum()))
    n_neg = max(1, int((y_np[tr_lab_idx] == 0).sum()))
    pw = torch.tensor([min(10.0, (n_neg / n_pos) * cfg["pw_scale"])], dtype=torch.float32)

    rng = np.random.default_rng(seed)
    best_ap, best_state, best_va = -1.0, None, None
    for ep in range(cfg["epochs"]):
        model.train()
        perm = rng.permutation(tr_lab_idx)
        half = len(perm) // 2
        target, context = perm[:half], perm[half:]
        mlab_tr = torch.full((n29,), 2, dtype=torch.long)
        mlab_tr[context] = y_t[context]
        lg = model(X_t[:n29], es_tr, ed_tr, mlab_tr)
        tt = torch.from_numpy(target)
        loss = F.binary_cross_entropy_with_logits(lg[tt], y_t[tt].to(torch.float32), pos_weight=pw)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 4 and (ep % 2 == 1 or ep == cfg["epochs"] - 1):
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(X_t[:n34], es_va, ed_va, mlab_va)[va_lab_idx]).numpy()
                ap = float(average_precision_score(y_va, vp))
                if ap > best_ap:
                    best_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_va = vp.astype(np.float64)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_lg = model(X_t, es_te, ed_te, mlab_te)
        te_p = torch.sigmoid(te_lg[te_lab_idx]).numpy().astype(np.float64)
        va_orig = torch.sigmoid(model(X_t[:n34], es_va, ed_va, mlab_va)[va_lab_idx]).numpy()

    g1 = None
    if check_gate1:
        Xp = X_t.clone()
        Xp[n34:] = torch.randn_like(Xp[n34:]) * 5.0
        with torch.no_grad():
            va_p = torch.sigmoid(model(Xp[:n34], es_va, ed_va, mlab_va)[va_lab_idx]).numpy()
        g1 = float(np.max(np.abs(va_orig - va_p)))
    return best_va, te_p, best_ap, g1


def train_eval_care_ell(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    n, n29, n34 = data["n"], data["n29"], data["n34"]
    X_t = torch.from_numpy(data["X"])
    y_np = data["y"]
    y_t = torch.from_numpy(y_np)

    tr_lab_idx = torch.from_numpy(np.where(y_np[:n29] >= 0)[0])
    va_lab_idx = np.where((np.arange(n34) >= n29) & (y_np[:n34] >= 0))[0]
    te_lab_idx = np.where((np.arange(n) >= n34) & (y_np >= 0))[0]
    y_va = y_np[va_lab_idx]

    rel_tr = slice_prefix(data["rel_edges_np"], data["rel_ids"], n29)
    rel_va = slice_prefix(data["rel_edges_np"], data["rel_ids"], n34)
    rel_te = slice_prefix(data["rel_edges_np"], data["rel_ids"], n)

    model = M.CAREGNNModel(X_t.size(1), cfg["embed_dim"], len(data["rel_ids"]), lambda_1=cfg["lambda_1"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    n_pos = max(1, int((y_np[tr_lab_idx.numpy()] == 1).sum()))
    n_neg = max(1, int((y_np[tr_lab_idx.numpy()] == 0).sum()))
    pw = torch.tensor([min(10.0, n_neg / n_pos)], dtype=torch.float32)

    best_ap, best_state, best_thresh, best_pr, best_va = -1.0, None, None, None, None
    for ep in range(cfg["epochs"]):
        model.train()
        lg, ls = model(X_t[:n29], rel_tr, update_rl=(ep > 0))
        yt = y_t[tr_lab_idx].to(torch.float32)
        loss = (
            F.binary_cross_entropy_with_logits(lg[tr_lab_idx], yt, pos_weight=pw)
            + cfg["lambda_1"] * F.binary_cross_entropy_with_logits(ls[tr_lab_idx], yt, pos_weight=pw)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 6:
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(X_t[:n34], rel_va)[0][va_lab_idx]).numpy()
                ap = float(average_precision_score(y_va, vp))
                if ap > best_ap:
                    best_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_thresh = list(model.train_dist_thresh)
                    best_pr = list(model.p_r)
                    best_va = vp.astype(np.float64)

    model.load_state_dict(best_state)
    model.train_dist_thresh = best_thresh
    model.p_r = best_pr
    model.eval()
    with torch.no_grad():
        te_p = torch.sigmoid(model(X_t, rel_te)[0][te_lab_idx]).numpy().astype(np.float64)
        va_orig = torch.sigmoid(model(X_t[:n34], rel_va)[0][va_lab_idx]).numpy()
    g1 = None
    if check_gate1:
        Xp = X_t.clone()
        Xp[n34:] = torch.randn_like(Xp[n34:]) * 5.0
        with torch.no_grad():
            va_p = torch.sigmoid(model(Xp[:n34], rel_va)[0][va_lab_idx]).numpy()
        g1 = float(np.max(np.abs(va_orig - va_p)))
    return best_va, te_p, best_ap, g1


def train_eval_pcgnn_ell(data, seed: int, cfg: Dict[str, Any], check_gate1: bool = False):
    C.set_seed(seed)
    n, n29, n34 = data["n"], data["n29"], data["n34"]
    X_t = torch.from_numpy(data["X"])
    y_np = data["y"]
    y_t = torch.from_numpy(y_np)

    tr_lab_idx = np.where(y_np[:n29] >= 0)[0]
    y_tr_lab = y_np[tr_lab_idx]
    va_lab_idx = np.where((np.arange(n34) >= n29) & (y_np[:n34] >= 0))[0]
    te_lab_idx = np.where((np.arange(n) >= n34) & (y_np >= 0))[0]
    y_va = y_np[va_lab_idx]

    rel_tr = slice_prefix(data["rel_edges_np"], data["rel_ids"], n29)
    rel_va = slice_prefix(data["rel_edges_np"], data["rel_ids"], n34)
    rel_te = slice_prefix(data["rel_edges_np"], data["rel_ids"], n)

    deg = np.zeros(n29, dtype=np.int64)
    for _, ed in rel_tr:
        np.add.at(deg, ed.numpy(), 1)

    model = M.PCGNNModel(X_t.size(1), cfg["embed_dim"], len(data["rel_ids"]), rho=cfg["rho"], lambda_1=0.5)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    best_ap, best_state, best_thresh, best_va = -1.0, None, None, None
    for ep in range(cfg["epochs"]):
        model.train()
        picked = M.pick_balanced_nodes(tr_lab_idx, y_tr_lab, deg, rng, neg_to_pos=cfg["neg_to_pos"])
        pt = torch.from_numpy(picked)
        lg, ld = model(X_t[:n29], rel_tr)
        yp = y_t[pt].to(torch.float32)
        loss = (
            F.binary_cross_entropy_with_logits(lg[pt], yp)
            + 0.5 * F.binary_cross_entropy_with_logits(ld[pt], yp)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        if ep >= 6:
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(X_t[:n34], rel_va)[0][va_lab_idx]).numpy()
                ap = float(average_precision_score(y_va, vp))
                if ap > best_ap:
                    best_ap = ap
                    best_state = copy.deepcopy(model.state_dict())
                    best_thresh = list(model.train_dist_thresh)
                    best_va = vp.astype(np.float64)

    model.load_state_dict(best_state)
    model.train_dist_thresh = best_thresh
    model.eval()
    with torch.no_grad():
        te_p = torch.sigmoid(model(X_t, rel_te)[0][te_lab_idx]).numpy().astype(np.float64)
        va_orig = torch.sigmoid(model(X_t[:n34], rel_va)[0][va_lab_idx]).numpy()
    g1 = None
    if check_gate1:
        Xp = X_t.clone()
        Xp[n34:] = torch.randn_like(Xp[n34:]) * 5.0
        with torch.no_grad():
            va_p = torch.sigmoid(model(Xp[:n34], rel_va)[0][va_lab_idx]).numpy()
        g1 = float(np.max(np.abs(va_orig - va_p)))
    return best_va, te_p, best_ap, g1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()
    t0 = time.time()
    C.log("Loading Elliptic++ cache...")
    data = load_elliptic_data()
    te_lab = (data["steps"] >= 35) & (data["y"] >= 0)
    y_te = data["y"][te_lab]
    t_te = data["steps"][te_lab]
    calm_mask, peak_mask, _ = BS.make_chronological_regime_masks(y_te, t_te, n_bins=5, n_quiet_bins=1)

    refs = C.load_reference_models("elliptic")
    lgbm_ref_overall_fa = refs["LightGBM"]["lgbm_ref_overall_fa"]
    lgbm_ref_calm_fa = refs["LightGBM"]["lgbm_ref_calm_fa"]

    grids = {
        "GTAN": (train_eval_gtan_ell, [
            {"hidden_dim": 16, "lr": 3e-3, "pw_scale": 1.0, "epochs": 20},
            {"hidden_dim": 24, "lr": 2e-3, "pw_scale": 0.5, "epochs": 20},
        ]),
        "CARE-GNN": (train_eval_care_ell, [
            {"embed_dim": 64, "lr": 3e-3, "lambda_1": 0.5, "epochs": 35},
            {"embed_dim": 64, "lr": 2e-3, "lambda_1": 1.0, "epochs": 35},
        ]),
        "PC-GNN": (train_eval_pcgnn_ell, [
            {"embed_dim": 64, "lr": 3e-3, "rho": 0.5, "neg_to_pos": 3.0, "epochs": 35},
            {"embed_dim": 64, "lr": 2e-3, "rho": 0.7, "neg_to_pos": 5.0, "epochs": 35},
        ]),
    }

    results: Dict[str, Any] = {
        "dataset": "elliptic_pp",
        "seeds": SEEDS,
        "tuned_configs": {},
        "leak_gate1": {},
        "models": {},
        "full_vs_baseline_wins": {},
        "notes": {
            "TGN": "Structurally N/A on Elliptic++: each node is a one-time Bitcoin transaction with no recurring account/entity IDs."
        },
    }

    target_names = [args.only] if args.only else list(grids.keys())
    out_json = OUT_DIR / (f"elliptic_{args.only.lower().replace('-', '')}.json" if args.only else "elliptic_baselines.json")
    for name in target_names:
        fn, cfgs = grids[name]
        tm = time.time()
        C.log(f"=== Tuning {name} on Elliptic++ (seed 42, {len(cfgs)} configs) ===")
        best_cfg, best_ap, best_s42 = None, -1.0, None
        for ci, cfg in enumerate(cfgs):
            vp, tp, ap, g1 = fn(data, 42, cfg, check_gate1=(ci == 0))
            C.log(f"  {name} cfg {ci} {cfg} -> val PR-AUC={ap:.5f}")
            if ap > best_ap:
                best_ap = ap
                best_cfg = cfg
                best_s42 = (vp, tp, ap, g1)

        if best_s42[3] is None:
            best_s42 = fn(data, 42, best_cfg, check_gate1=True)

        results["tuned_configs"][name] = best_cfg
        results["leak_gate1"][name] = {"max_val_delta": best_s42[3], "pass": bool(best_s42[3] == 0.0)}
        val_runs, te_runs = [best_s42[0]], [best_s42[1]]
        for seed in SEEDS[1:]:
            vp, tp, _, _ = fn(data, seed, best_cfg, check_gate1=False)
            val_runs.append(vp)
            te_runs.append(tp)
        C.log(f"  {name} finished 5 seeds in {time.time() - tm:.1f}s")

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
        C.log("  " + C.format_metric_row(name, sc))
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    C.log(f"ELLIPTIC++ DONE in {results['elapsed_sec']}s!")


if __name__ == "__main__":
    main()
