#!/usr/bin/env python3
"""IEEE-CIS Diagnostic: Base Gated GNN (K=5) vs Base + Trained GRU (K=5) vs Base + Trained GRU (K=20).

Exact verified leak-free split and 30-day label-delay protocol from
<workspace>/hfi-improvement-work/run_ieee_cis_gated_gnn_residual.py:
  - Train:   [0, 413378)
  - Val ES:  [413378, 457668)  (early stopping)
  - Val Cal: [457668, 501959)  (fusion weight calibration)
  - Test:    [501959, 590540)  (88,581 rows, 3,083 fraud, 3.48%)
  - GNN inputs: 283 no_v base features standardized on Train [0, TR_END)
  - LightGBM baseline: verified D_30d_no_v (30-day label delay) p_lgbm_full from
    <workspace>/hfi-improvement-work/results/ieee_cis_gated_gnn_residual_preds.npz (Test PR-AUC = 0.61091)
  - Reports BOTH standalone GNN/GRU metrics AND val_cal-calibrated logit-fusion stack metrics
    (PR-AUC, ROC-AUC, Recall@1% alert budget, Recall@5% alert budget, Recall@1% FPR, Recall@5% FPR).
  - Runs Gate 1 future-perturbation leakage check on every model family.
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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

THREADS = int(os.environ.get("TORCH_NUM_THREADS", "4"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch_geometric.utils import softmax as segment_softmax

sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.RG73_DIR))

import ieee_cis_residual_lib as L  # noqa: E402
from hybrid_fraud.models.causal_graph import CausalGraphHistory, build_causal_event_graph  # noqa: E402
import eval_gate as EG  # noqa: E402

torch.set_num_threads(THREADS)

OUT_DIR = Path(str(paths.IEEE_K20_RESULTS))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def recall_at_budget(y_true: np.ndarray, scores: np.ndarray, budget: float) -> float:
    n = len(y_true)
    pos = int(y_true.sum())
    if pos == 0 or n == 0:
        return 0.0
    k = max(1, int(round(budget * n)))
    top_idx = np.argsort(-scores, kind="mergesort")[:k]
    return float(y_true[top_idx].sum() / pos)


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, fpr_target: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.where(fpr <= fpr_target)[0]
    return float(tpr[idx[-1]]) if len(idx) else 0.0


def eval_all(y_true: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "recall_1pct": recall_at_budget(y_true, p, 0.01),
        "recall_5pct": recall_at_budget(y_true, p, 0.05),
        "recall_1pct_fpr": recall_at_fpr(y_true, p, 0.01),
        "recall_5pct_fpr": recall_at_fpr(y_true, p, 0.05),
    }


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def calibrate_logit_fusion(
    p_lgbm: np.ndarray,
    p_gnn: np.ndarray,
    y_cal: np.ndarray,
    cal_s: int,
    cal_e: int,
) -> Tuple[float, np.ndarray]:
    """Grid-search weight w in [0, 1] on val_cal PR-AUC only:
    z = (1 - w) * logit(p_lgbm) + w * logit(p_gnn)."""
    zl = logit(p_lgbm)
    zg = logit(p_gnn)
    best_w, best_ap = 0.0, -1.0
    for w in np.linspace(0.0, 0.60, 61):
        p_c = sigmoid((1.0 - w) * zl[cal_s:cal_e] + w * zg[cal_s:cal_e])
        ap = float(average_precision_score(y_cal, p_c))
        if ap > best_ap:
            best_ap = ap
            best_w = float(w)
    p_fus = sigmoid((1.0 - best_w) * zl + best_w * zg)
    return best_w, p_fus


def build_ieee_windows(x_std: np.ndarray, ents: List[np.ndarray], k_recent: int) -> List[tuple]:
    hist = CausalGraphHistory(k_recent=k_recent)
    wins = []
    for a, b in [(0, L.TR_END), (L.ES_S, L.ES_E), (L.CAL_S, L.CAL_E), (L.TE_S, L.TE_E)]:
        for s in range(a, b, L.WIN):
            e = min(b, s + L.WIN)
            xa, ei, dt, n_ctx, ed = build_causal_event_graph(
                x_std[s:e], L.times[s:e], [c[s:e] for c in ents],
                k_recent=k_recent, history=hist, return_edge_dir=True,
            )
            wins.append((xa, ei, dt, ed, n_ctx, s, e))
    return wins


class TemporalGRUGNN_IEEE(nn.Module):
    """Exact same TemporalGRUGNN design as S-FFSD, adapted to IEEE-CIS (hidden_dim=64, out_dim=1)."""

    def __init__(self, in_dim: int, gate_state: Dict[str, torch.Tensor], seed: int):
        super().__init__()
        self.gnn = L.make_model(in_dim, gate_state, seed=seed)
        h_dim = 64
        self.gru_cell = nn.GRUCell(h_dim, h_dim)
        self.hist_proj = nn.Linear(h_dim, h_dim)
        self.norm = nn.LayerNorm(h_dim)
        self.classifier = nn.Linear(h_dim, 1)

    def forward_window(self, xa, ei, dt, ed, n_ctx) -> torch.Tensor:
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


def score_windows_any(model: nn.Module, mode: str, wins: List[tuple]) -> np.ndarray:
    model.eval()
    ps = []
    with torch.no_grad():
        for xa, ei, dt, ed, n_ctx, s, e in wins:
            if mode == "base":
                h = model.encode(xa, ei, edge_dt=dt, time_scale=L.TIME_SCALE, edge_dir=ed)
                logit_ = model.classifier(h)[n_ctx:].squeeze(-1)
            else:
                logit_ = model.forward_window(xa, ei, dt, ed, n_ctx)
            ps.append(torch.sigmoid(logit_).numpy().astype(np.float64))
    return np.concatenate(ps)


def train_one_ieee(
    mode: str,
    wins: List[tuple],
    in_dim: int,
    gate_state: Dict[str, torch.Tensor],
    seed: int,
    epochs: int = 12,
    tag: str = "",
) -> Tuple[nn.Module, np.ndarray, Dict[str, Any]]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    if mode == "base":
        model = L.make_model(in_dim, gate_state, seed=seed)
    else:
        model = TemporalGRUGNN_IEEE(in_dim, gate_state, seed=seed)

    n_pos = max(1, int(L.y[:L.TR_END].sum()))
    n_neg = max(1, int(L.TR_END - n_pos))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([min(20.0, n_neg / n_pos)], dtype=torch.float32))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    es_wins = [w for w in wins if L.ES_S <= w[5] < L.ES_E]

    best_ap, best_ep, best_state, bad = -1.0, 0, None, 0
    curve = []
    for ep in range(1, epochs + 1):
        model.train()
        for xa, ei, dt, ed, n_ctx, s, e in wins:
            if s >= L.TR_END:
                continue
            lim = min(e, L.TR_END) - s
            opt.zero_grad(set_to_none=True)
            if mode == "base":
                logits = model(xa, ei, edge_dt=dt, time_scale=L.TIME_SCALE, edge_dir=ed)[n_ctx:].squeeze(-1)[:lim]
            else:
                logits = model.forward_window(xa, ei, dt, ed, n_ctx)[:lim]
            loss = crit(logits, torch.from_numpy(L.y[s: s + lim].astype(np.float32)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        p_es = score_windows_any(model, mode, es_wins)
        ap = float(average_precision_score(L.y[L.ES_S:L.ES_E], p_es))
        curve.append(round(ap, 6))
        log(f"  [{tag}] ep {ep:2d} val_es_pr={ap:.6f} ({time.time() - t0:.1f}s)")
        if ap > best_ap + 1e-5:
            best_ap, best_ep, bad = ap, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break

    model.load_state_dict(best_state)
    probs = score_windows_any(model, mode, wins)
    info = {
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_es_pr": round(best_ap, 6),
        "train_sec": round(time.time() - t0, 1),
        "curve": curve,
    }
    return model, probs, info


def gate1_leak_check(
    model: nn.Module,
    mode: str,
    x_std: np.ndarray,
    k_recent: int,
    orig_probs: np.ndarray,
) -> float:
    """Randomize all Test rows [TE_S, TE_E) and verify Val predictions [VAL_S, VAL_E) do not change."""
    rng = np.random.default_rng(12345)
    x_p = x_std.copy()
    n_te = L.N - L.TE_S
    x_p[L.TE_S:] = rng.normal(0.0, 5.0, size=(n_te, x_std.shape[1])).astype(np.float32)
    ents_p = []
    for ci, col in enumerate(L.ENTS):
        cp = col.copy()
        cp[L.TE_S:] = np.array([f"FAKE_{ci}_{k}" for k in range(n_te)], dtype=object)
        ents_p.append(cp)

    # Only need to build up to TE_E (or Val windows + Test windows)
    hist = CausalGraphHistory(k_recent=k_recent)
    val_wins_p = []
    for a, b in [(0, L.TR_END), (L.ES_S, L.ES_E), (L.CAL_S, L.CAL_E), (L.TE_S, L.TE_E)]:
        for s in range(a, b, L.WIN):
            e = min(b, s + L.WIN)
            xa, ei, dt, n_ctx, ed = build_causal_event_graph(
                x_p[s:e], L.times[s:e], [c[s:e] for c in ents_p],
                k_recent=k_recent, history=hist, return_edge_dir=True,
            )
            if L.VAL_S <= s < L.VAL_E:
                val_wins_p.append((xa, ei, dt, ed, n_ctx, s, e))
    p_val_p = score_windows_any(model, mode, val_wins_p)
    max_delta = float(np.max(np.abs(orig_probs[L.VAL_S:L.VAL_E] - p_val_p)))
    del x_p, ents_p, val_wins_p
    gc.collect()
    return max_delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="42,43,44")
    ap.add_argument("--configs", type=str, default="base_k5,gru_k5,gru_k20")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    req_configs = [c.strip() for c in args.configs.split(",")]

    t_all = time.time()
    log(f"IEEE-CIS run: seeds={seeds}, configs={req_configs}, threads={THREADS}")

    # Load verified LightGBM baseline predictions (D_30d_no_v, 30-day label delay)
    ref_npz = np.load(L.RESULTS / "ieee_cis_gated_gnn_residual_preds.npz")
    p_lgbm = ref_npz["p_lgbm_full"].astype(np.float64)
    lgbm_te = eval_all(L.y[L.TE_S:L.TE_E], p_lgbm[L.TE_S:L.TE_E])
    log(f"Verified LightGBM D_30d_no_v Test: PR={lgbm_te['pr_auc']:.5f} ROC={lgbm_te['roc_auc']:.5f} R@1%={lgbm_te['recall_1pct']:.4f} R@5%={lgbm_te['recall_5pct']:.4f}")

    # Load and standardize x_base_no_v strictly on Train [0, TR_END)
    x_base = np.load(L.CACHE / "x_base_no_v.npy")
    x_fit = x_base[:L.TR_END]
    mean = np.nanmean(x_fit, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    std = np.nanstd(x_fit, axis=0)
    std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0).astype(np.float32)
    x_clean = np.where(np.isfinite(x_base), x_base, mean)
    x_std = np.clip((x_clean - mean) / std, -10.0, 10.0).astype(np.float32)
    in_dim = x_std.shape[1]
    del x_base, x_fit, x_clean
    gc.collect()

    ck = torch.load(L.CKPT, map_location="cpu", weights_only=False)
    gate_state = ck["gate_prior_state_dict"]

    # Group configs by K to build windows once per K and free RAM before next K
    by_k: Dict[int, List[Tuple[str, str]]] = {}
    for cname in req_configs:
        if cname == "base_k5":
            by_k.setdefault(5, []).append(("base_k5", "base"))
        elif cname == "gru_k5":
            by_k.setdefault(5, []).append(("gru_k5", "gru"))
        elif cname == "gru_k20":
            by_k.setdefault(20, []).append(("gru_k20", "gru"))
        else:
            raise ValueError(cname)

    all_results: Dict[str, Any] = {
        "dataset": "IEEE-CIS (590,540 rows, 30-day label delay)",
        "seeds": seeds,
        "lgbm_d30d_no_v_test": lgbm_te,
        "configs": {},
    }
    preds_store: Dict[str, np.ndarray] = {"p_lgbm_full": p_lgbm.astype(np.float32)}

    y_cal = L.y[L.CAL_S:L.CAL_E]
    y_te = L.y[L.TE_S:L.TE_E]

    for k_rec, clist in by_k.items():
        log(f"=== Building IEEE-CIS causal windows for K={k_rec} ===")
        tg = time.time()
        wins = build_ieee_windows(x_std, L.ENTS, k_recent=k_rec)
        total_edges = sum(int(w[1].size(1)) for w in wins)
        graph_sec = time.time() - tg
        log(f"  Built {len(wins)} windows for K={k_rec} in {graph_sec:.1f}s (total edges={total_edges:,})")

        for cname, mode in clist:
            log(f"--- Running {cname} (mode={mode}, K={k_rec}) ---")
            per_seed = []
            gnn_probs_all = np.zeros((len(seeds), L.N), dtype=np.float64)
            fus_probs_all = np.zeros((len(seeds), L.N), dtype=np.float64)
            gate1_delta = None

            for si, seed in enumerate(seeds):
                model, p_gnn, info = train_one_ieee(mode, wins, in_dim, gate_state, seed=seed, epochs=12, tag=f"{cname}_s{seed}")
                w_cal, p_fus = calibrate_logit_fusion(p_lgbm, p_gnn, y_cal, L.CAL_S, L.CAL_E)
                gnn_te = eval_all(y_te, p_gnn[L.TE_S:L.TE_E])
                fus_te = eval_all(y_te, p_fus[L.TE_S:L.TE_E])
                gnn_probs_all[si] = p_gnn
                fus_probs_all[si] = p_fus

                row = {
                    **info,
                    "fusion_w_gnn": round(w_cal, 4),
                    "gnn_test": gnn_te,
                    "fusion_test": fus_te,
                }
                per_seed.append(row)
                log(
                    f"  {cname} s{seed}: GNN PR={gnn_te['pr_auc']:.4f} ROC={gnn_te['roc_auc']:.4f} | "
                    f"Fusion(w={w_cal:.2f}) PR={fus_te['pr_auc']:.4f} ROC={fus_te['roc_auc']:.4f} "
                    f"R@1%={fus_te['recall_1pct']:.4f} R@5%={fus_te['recall_5pct']:.4f} ({info['train_sec']:.1f}s)"
                )

                if si == 0:
                    gate1_delta = gate1_leak_check(model, mode, x_std, k_rec, p_gnn)
                    log(f"  [{cname}] Gate 1 future-perturbation Val max|Delta| = {gate1_delta:.3e}")

            gnn_ens_te = eval_all(y_te, gnn_probs_all.mean(axis=0)[L.TE_S:L.TE_E])
            w_ens, p_fus_ens = calibrate_logit_fusion(p_lgbm, gnn_probs_all.mean(axis=0), y_cal, L.CAL_S, L.CAL_E)
            fus_ens_te = eval_all(y_te, p_fus_ens[L.TE_S:L.TE_E])

            summ = {
                "name": cname,
                "mode": mode,
                "k_recent": k_rec,
                "graph_build_sec": round(graph_sec, 1),
                "total_edges": total_edges,
                "gate1_val_max_delta": gate1_delta,
                "gnn_pr_mean": float(np.mean([r["gnn_test"]["pr_auc"] for r in per_seed])),
                "gnn_pr_std": float(np.std([r["gnn_test"]["pr_auc"] for r in per_seed])),
                "gnn_roc_mean": float(np.mean([r["gnn_test"]["roc_auc"] for r in per_seed])),
                "gnn_roc_std": float(np.std([r["gnn_test"]["roc_auc"] for r in per_seed])),
                "gnn_r1_mean": float(np.mean([r["gnn_test"]["recall_1pct"] for r in per_seed])),
                "gnn_r5_mean": float(np.mean([r["gnn_test"]["recall_5pct"] for r in per_seed])),
                "fus_pr_mean": float(np.mean([r["fusion_test"]["pr_auc"] for r in per_seed])),
                "fus_pr_std": float(np.std([r["fusion_test"]["pr_auc"] for r in per_seed])),
                "fus_roc_mean": float(np.mean([r["fusion_test"]["roc_auc"] for r in per_seed])),
                "fus_roc_std": float(np.std([r["fusion_test"]["roc_auc"] for r in per_seed])),
                "fus_r1_mean": float(np.mean([r["fusion_test"]["recall_1pct"] for r in per_seed])),
                "fus_r5_mean": float(np.mean([r["fusion_test"]["recall_5pct"] for r in per_seed])),
                "train_sec_mean": float(np.mean([r["train_sec"] for r in per_seed])),
                "gnn_ens_test": gnn_ens_te,
                "fus_ens_w": round(w_ens, 4),
                "fus_ens_test": fus_ens_te,
                "per_seed": per_seed,
            }
            all_results["configs"][cname] = summ
            preds_store[f"{cname}_gnn"] = gnn_probs_all.astype(np.float32)
            preds_store[f"{cname}_fus"] = fus_probs_all.astype(np.float32)

            # Save incremental checkpoint after every config so progress is never lost
            (OUT_DIR / "ieee_k20_results.json").write_text(json.dumps(all_results, indent=2))
            log(
                f"==> {cname}: GNN PR={summ['gnn_pr_mean']:.4f}±{summ['gnn_pr_std']:.4f} ROC={summ['gnn_roc_mean']:.4f} | "
                f"Fusion PR={summ['fus_pr_mean']:.4f}±{summ['fus_pr_std']:.4f} ROC={summ['fus_roc_mean']:.4f} "
                f"({summ['train_sec_mean']:.1f}s/seed)"
            )

        del wins
        gc.collect()

    all_results["elapsed_sec"] = round(time.time() - t_all, 1)
    (OUT_DIR / "ieee_k20_results.json").write_text(json.dumps(all_results, indent=2))
    np.savez_compressed(OUT_DIR / "ieee_k20_preds.npz", **preds_store)
    log(f"ALL DONE in {all_results['elapsed_sec']}s -> {OUT_DIR / 'ieee_k20_results.json'}")


if __name__ == "__main__":
    main()
