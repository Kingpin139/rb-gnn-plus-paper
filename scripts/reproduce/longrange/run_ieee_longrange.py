#!/usr/bin/env python3
"""RG-82: Long-Range Dependency Layer (T-GRAB A/B/C) on IEEE-CIS (3 seeds: 42, 43, 44).

Exact RG-80 scorecard setup:
  - Train:   [0, 413378)
  - Val ES:  [413378, 457668)
  - Val Cal: [457668, 501959)  (alpha/fusion weights + CalmPeriodGuard fit strictly here)
  - Test:    [501959, 590540)  (88,581 rows, 3,083 frauds, top-5% = 4,429 alerts)
  - Strict 30-day label delay (2,592,000s) + Leak Gate 1F + Leak Gate 2.

Compares head-to-head:
  - Baselines: Scorecard LightGBM (s17), 3-seed Causal LightGBM, Main Model (K=20 GRU + CalmPeriodGuard)
  - Stage-1 Flat: D_30d_no_v + A+B+C in Stage-1 LightGBM
  - Sequential Complementary Stage-2 Layer (chronological expanding-window OOF init_score = causal logit):
    A-only, B-only, C-only, ABC, plus ABC + K=20 GRU (without and with CalmPeriodGuard)
  - Parallel 4th Engine: standalone Long-Range LightGBM (A+B+C only), fused in parallel with Causal LightGBM
    and K=20 GRU via validation-tuned logit fusion (without and with CalmPeriodGuard)

Saves incremental per-seed JSON + NPZ caches so progress survives any interruption.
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
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TORCH_NUM_THREADS"] = "8"
os.environ["OMP_NUM_THREADS"] = "8"

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(paths.SRC_DIR))
sys.path.insert(0, str(paths.LIB_DIR))
sys.path.insert(0, str(paths.IEEE_K20_DIR))
sys.path.append(str(paths.SCORECARD_DIR))
sys.path.insert(0, str(paths.LONGRANGE_DIR))

import ieee_cis_residual_lib as L  # noqa: E402
import run_ieee_k20 as IK  # noqa: E402
import bank_scorer as BS  # noqa: E402
import ieee_longrange_features as ILRF  # noqa: E402

OUT = Path(str(paths.LONGRANGE_DIR))
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 43, 44]
THREADS = 8
L.THREADS = THREADS


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def load_raw_amt() -> np.ndarray:
    sp_tx = np.load(L.CACHE / "split_arrays.npz")["tx_ids"]
    df = pd.read_csv(
        str(paths.IEEE_DATA) + "/train_transaction.csv",
        usecols=["TransactionID", "TransactionDT", "TransactionAmt"],
    )
    df = df.sort_values(["TransactionDT", "TransactionID"], kind="stable").reset_index(drop=True)
    assert np.array_equal(df["TransactionID"].to_numpy(), sp_tx), "tx_id alignment mismatch"
    return df["TransactionAmt"].to_numpy(dtype=np.float64)


def fit_lgbm_stage1(X, y_all, tr_idx, es_s, es_e, seed: int):
    clf = lgb.LGBMClassifier(
        n_estimators=1200, learning_rate=0.05, num_leaves=127, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
        random_state=seed, n_jobs=THREADS, verbose=-1,
    )
    clf.fit(
        X[tr_idx], y_all[tr_idx],
        eval_set=[(X[es_s:es_e], y_all[es_s:es_e])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)],
    )
    return clf


def fit_lgbm_stage2_resid(X_tr, y_tr, init_tr, X_es, y_es, init_es, seed: int):
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": THREADS,
        "verbose": -1,
        "seed": seed,
    }
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=init_tr)
    des = lgb.Dataset(X_es, label=y_es, init_score=init_es, reference=dtr)
    bst = lgb.train(
        params, dtr, num_boost_round=800, valid_sets=[des],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return bst


def fit_lgbm_parallel_lr(X_lr, y_all, tr_end, es_s, es_e, seed: int):
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": THREADS,
        "verbose": -1,
        "seed": seed,
    }
    dtr = lgb.Dataset(X_lr[:tr_end], label=y_all[:tr_end])
    des = lgb.Dataset(X_lr[es_s:es_e], label=y_all[es_s:es_e], reference=dtr)
    bst = lgb.train(
        params, dtr, num_boost_round=1000, valid_sets=[des],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    return bst


def tune_2way_logit_fusion(p1: np.ndarray, p2: np.ndarray, y_cal: np.ndarray, cal_s: int, cal_e: int) -> Tuple[float, np.ndarray]:
    z1, z2 = logit(p1), logit(p2)
    best_w, best_ap = 0.0, -1.0
    for w in np.linspace(0.0, 1.0, 41):
        ap = float(average_precision_score(y_cal, (1.0 - w) * z1[cal_s:cal_e] + w * z2[cal_s:cal_e]))
        if ap > best_ap:
            best_ap = ap
            best_w = float(w)
    return best_w, sigmoid((1.0 - best_w) * z1 + best_w * z2)


def tune_3way_logit_fusion(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, y_cal: np.ndarray, cal_s: int, cal_e: int) -> Tuple[Tuple[float, float, float], np.ndarray]:
    z1, z2, z3 = logit(p1), logit(p2), logit(p3)
    best_w, best_ap = (1.0, 0.0, 0.0), -1.0
    grid = np.linspace(0.0, 1.0, 21)
    for w2 in grid:
        for w3 in grid:
            w1 = 1.0 - w2 - w3
            if w1 < -1e-9:
                continue
            w1 = max(0.0, w1)
            ap = float(average_precision_score(y_cal, w1 * z1[cal_s:cal_e] + w2 * z2[cal_s:cal_e] + w3 * z3[cal_s:cal_e]))
            if ap > best_ap:
                best_ap = ap
                best_w = (float(w1), float(w2), float(w3))
    w1, w2, w3 = best_w
    return best_w, sigmoid(w1 * z1 + w2 * z2 + w3 * z3)


def tune_residual_alpha(z_base: np.ndarray, delta: np.ndarray, y_cal: np.ndarray, cal_s: int, cal_e: int) -> Tuple[float, np.ndarray]:
    best_a, best_ap = 0.0, -1.0
    for a in np.linspace(0.0, 1.5, 31):
        ap = float(average_precision_score(y_cal, z_base[cal_s:cal_e] + a * delta[cal_s:cal_e]))
        if ap > best_ap:
            best_ap = ap
            best_a = float(a)
    return best_a, sigmoid(z_base + best_a * delta)


def main():
    t0 = time.time()
    log("=== RG-82 IEEE-CIS: Long-Range Dependency Layer (Sequential vs Parallel 4th Engine) ===")

    y_all = L.y.astype(np.int32)
    times = L.times.astype(np.float64)
    n = len(y_all)
    cal_mask = np.zeros(n, dtype=bool); cal_mask[L.CAL_S:L.CAL_E] = True
    te_mask = np.zeros(n, dtype=bool); te_mask[L.TE_S:L.TE_E] = True
    y_cal = y_all[cal_mask]
    y_te = y_all[te_mask]
    t_te = times[te_mask]

    calm_mask, peak_mask, _ = BS.make_chronological_regime_masks(y_te, t_te, n_bins=10, n_quiet_bins=2)
    p_lgbm_ref = np.load(str(paths.IMPROVEMENT_RESULTS) + "/ieee_cis_gated_gnn_residual_preds.npz")["p_lgbm_full"].astype(np.float64)
    th_ref = float(np.quantile(p_lgbm_ref[cal_mask], 0.95))
    al_ref = p_lgbm_ref[te_mask] >= th_ref
    lgbm_ref_overall_fa = int((al_ref & (y_te == 0)).sum())
    lgbm_ref_calm_fa = int((al_ref[calm_mask] & (y_te[calm_mask] == 0)).sum())
    log(f"Reference LightGBM (scorecard): overall_fa={lgbm_ref_overall_fa}, calm_fa={lgbm_ref_calm_fa}")

    # 1. Compute or load IEEE-CIS long-range A/B/C features + verify Leak Gate 1F
    lr_path = OUT / "ieee_lr_features.npy"
    lr_meta_path = OUT / "ieee_lr_meta.json"
    gate1f_path = OUT / "ieee_gate1f.json"

    entities = {name: arr for name, arr in zip(L.ENTITY_ORDER, L.ENTS)}
    amt = load_raw_amt()

    if lr_path.exists() and lr_meta_path.exists() and gate1f_path.exists():
        log(f"Loading cached IEEE-CIS long-range features from {lr_path}")
        X_lr = np.load(lr_path)
        meta = json.loads(lr_meta_path.read_text())
        lr_names = meta["feature_names"]
        groups = meta["groups"]
        gate1f = json.loads(gate1f_path.read_text())
    else:
        tf = time.time()
        X_lr, lr_names, groups = ILRF.compute_ieee_longrange_features(times, amt, y_all, entities)
        log(f"Computed {X_lr.shape[1]} IEEE-CIS long-range features in {time.time()-tf:.1f}s")
        np.save(lr_path, X_lr)
        lr_meta_path.write_text(json.dumps({"feature_names": lr_names, "groups": groups}, indent=2))

        tg = time.time()
        gate1f = ILRF.verify_ieee_causality(times, amt, y_all, entities, X_lr, probe_idx=L.TE_S)
        log(f"IEEE-CIS Leak Gate 1F in {time.time()-tg:.1f}s: {gate1f}")
        assert gate1f["gate1f_pass"], f"IEEE-CIS Leak Gate 1F FAILED: {gate1f}"
        gate1f_path.write_text(json.dumps(gate1f, indent=2))

    # 2. Load D_30d_no_v base matrix
    x_base = np.load(L.CACHE / "x_base_no_v.npy")
    gb = np.load(L.CACHE / "group_b.npy")
    gc30 = np.load(L.CACHE / "group_c_30d.npy")
    X_nov = np.hstack([x_base, gb, gc30]).astype(np.float32)
    del x_base, gb, gc30; gc.collect()

    # 3. Build or load chronological expanding-window OOF causal logits on Train [B1..B4] (seed 42, reusable across Stage-2)
    oof_path = OUT / "ieee_oof_causal_logits.npz"
    if oof_path.exists():
        log(f"Loading cached chronological OOF causal logits from {oof_path}")
        zo = np.load(oof_path)
        oof_z = zo["oof_z"].astype(np.float64)
        oof_mask = zo["oof_mask"].astype(bool)
    else:
        toof = time.time()
        cuts = L.CUTS  # 5 chronological blocks on Train [0, TR_END)
        oof_z = np.zeros(n, dtype=np.float64)
        oof_mask = np.zeros(n, dtype=bool)
        for b in range(1, 5):
            e_tr = cuts[b]
            s_pr, e_pr = cuts[b], cuts[b + 1]
            # Strictly chronological internal ES: last 15% of [0, e_tr)
            es_split = int(e_tr * 0.85)
            clf_b = fit_lgbm_stage1(X_nov, y_all, np.arange(0, es_split), es_split, e_tr, seed=42 + 100 * b)
            raw_p = clf_b.booster_.predict(X_nov[s_pr:e_pr], num_iteration=clf_b.best_iteration_, raw_score=True)
            oof_z[s_pr:e_pr] = raw_p
            oof_mask[s_pr:e_pr] = True
            log(f"  OOF block {b}/4 [{s_pr}:{e_pr}) done (best_it={clf_b.best_iteration_})")
            del clf_b; gc.collect()
        np.savez_compressed(oof_path, oof_z=oof_z.astype(np.float32), oof_mask=oof_mask)
        log(f"Built chronological OOF causal logits in {time.time()-toof:.1f}s (OOF PR-AUC={average_precision_score(y_all[oof_mask], oof_z[oof_mask]):.4f})")

    # Load cached 3-seed K=20 GRU predictions from RG-80
    c20 = np.load(str(paths.SCORECARD_OUT) + "/ieee_gru_k20_preds.npz")
    k20_gnn_runs = [c20["gru_k20_gnn"][i].astype(np.float64) for i in range(3)]
    k20_fus_runs = [c20["gru_k20_fus"][i].astype(np.float64) for i in range(3)]

    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)
    cal_len = L.CAL_E - L.CAL_S

    # 4. Run 3 seeds (42, 43, 44) with per-seed caching
    runs: Dict[str, List[np.ndarray]] = {
        "lgbm_base_3seed": [],
        "stage1_flat_ABC": [],
        "stage2_resid_A": [],
        "stage2_resid_B": [],
        "stage2_resid_C": [],
        "stage2_resid_ABC": [],
        "parallel_lr_standalone": [],
        "parallel_lgbm_plus_lr": [],
        "stage2_resid_ABC_plus_k20_noguard": [],
        "parallel_4engine_k20_noguard": [],
    }
    guard_val_runs: Dict[str, List[np.ndarray]] = {
        "main_k20_guard": [],
        "stage2_resid_ABC_plus_k20_guard": [],
        "parallel_4engine_k20_guard": [],
    }
    guard_te_runs: Dict[str, List[np.ndarray]] = {
        "main_k20_guard": [],
        "stage2_resid_ABC_plus_k20_guard": [],
        "parallel_4engine_k20_guard": [],
    }

    alphas_abc, par_w2_list, par_w3_list, seq_wk20_list = [], [], [], []
    gain_by_group_s42: Dict[str, Dict[str, float]] = {}
    top_feats_s42: Dict[str, List] = {}
    gate2_seq = None
    gate2_par = None

    X_flat = np.hstack([X_nov, X_lr]).astype(np.float32)

    for idx_s, seed in enumerate(SEEDS):
        ts = time.time()
        log(f"--- IEEE-CIS Seed {seed} ---")

        # (a) Reuse cached 3-seed baseline LightGBM from rg81 if present, else train
        rg81_base = Path(str(paths.SHORT_LONG_OUT) + f"/lgbm_base_seed{seed}.npy")
        p_base_cache = OUT / f"ieee_base_seed{seed}.npy"
        if rg81_base.exists():
            p_base = np.load(rg81_base).astype(np.float64)
            z_base = logit(p_base)
        elif p_base_cache.exists():
            p_base = np.load(p_base_cache).astype(np.float64)
            z_base = logit(p_base)
        else:
            m_b = fit_lgbm_stage1(X_nov, y_all, np.arange(0, L.TR_END), L.ES_S, L.ES_E, seed)
            p_base = m_b.predict_proba(X_nov)[:, 1].astype(np.float64)
            z_base = logit(p_base)
            np.save(p_base_cache, p_base.astype(np.float32))
            del m_b; gc.collect()
        runs["lgbm_base_3seed"].append(p_base)

        # (b) Stage-1 Flat (D_30d_no_v + A+B+C)
        p_flat_cache = OUT / f"ieee_flat_ABC_seed{seed}.npy"
        if p_flat_cache.exists():
            p_flat = np.load(p_flat_cache).astype(np.float64)
        else:
            m_f = fit_lgbm_stage1(X_flat, y_all, np.arange(0, L.TR_END), L.ES_S, L.ES_E, seed)
            p_flat = m_f.predict_proba(X_flat)[:, 1].astype(np.float64)
            np.save(p_flat_cache, p_flat.astype(np.float32))
            del m_f; gc.collect()
        runs["stage1_flat_ABC"].append(p_flat)
        log(f"  stage1_flat_ABC s{seed}: Test PR={average_precision_score(y_te, p_flat[te_mask]):.4f}")

        # (c) Sequential Complementary Stage-2 Residual models: A, B, C, ABC
        for tag, col_idx in [
            ("stage2_resid_A", groups["A_periodicity"]),
            ("stage2_resid_B", groups["B_delayed_cause"]),
            ("stage2_resid_C", groups["C_multihop_graph"]),
            ("stage2_resid_ABC", list(range(X_lr.shape[1]))),
        ]:
            X_s2_tr = np.column_stack([X_lr[oof_mask][:, col_idx], oof_z[oof_mask]]).astype(np.float32)
            X_s2_es = np.column_stack([X_lr[L.ES_S:L.ES_E][:, col_idx], z_base[L.ES_S:L.ES_E]]).astype(np.float32)
            X_s2_all = np.column_stack([X_lr[:, col_idx], z_base]).astype(np.float32)

            bst_s2 = fit_lgbm_stage2_resid(
                X_s2_tr, y_all[oof_mask], oof_z[oof_mask],
                X_s2_es, y_all[L.ES_S:L.ES_E], z_base[L.ES_S:L.ES_E],
                seed=seed + 500,
            )
            delta = bst_s2.predict(X_s2_all, num_iteration=bst_s2.best_iteration, raw_score=True)
            alpha, p_s2 = tune_residual_alpha(z_base, delta, y_cal, L.CAL_S, L.CAL_E)
            runs[tag].append(p_s2)
            if tag == "stage2_resid_ABC":
                alphas_abc.append(alpha)
                if idx_s == 0:
                    gains = bst_s2.feature_importance(importance_type="gain")
                    tot_g = max(1e-12, float(gains.sum()))
                    fnames = lr_names + ["stage1_causal_logit"]
                    gmap = {f: float(g) / tot_g for f, g in zip(fnames, gains)}
                    gain_by_group_s42["stage2_resid_ABC"] = {
                        "A_periodicity": round(sum(gmap[lr_names[i]] for i in groups["A_periodicity"]), 4),
                        "B_delayed_cause": round(sum(gmap[lr_names[i]] for i in groups["B_delayed_cause"]), 4),
                        "C_multihop_graph": round(sum(gmap[lr_names[i]] for i in groups["C_multihop_graph"]), 4),
                        "stage1_causal_logit": round(gmap["stage1_causal_logit"], 4),
                    }
                    top_feats_s42["stage2_resid_ABC"] = sorted(
                        [[f, round(v, 4)] for f, v in gmap.items()], key=lambda x: -x[1]
                    )[:10]
            log(f"  {tag:18s} s{seed}: best_it={bst_s2.best_iteration:3d}, alpha={alpha:.2f}, Test PR={average_precision_score(y_te, p_s2[te_mask]):.4f}")
            del bst_s2, X_s2_tr, X_s2_es, X_s2_all; gc.collect()

        # (d) Parallel 4th Engine: standalone Long-Range LightGBM trained ONLY on A+B+C
        bst_par = fit_lgbm_parallel_lr(X_lr, y_all, L.TR_END, L.ES_S, L.ES_E, seed=seed + 900)
        p_par = bst_par.predict(X_lr, num_iteration=bst_par.best_iteration).astype(np.float64)
        runs["parallel_lr_standalone"].append(p_par)
        if idx_s == 0:
            gains_p = bst_par.feature_importance(importance_type="gain")
            tot_gp = max(1e-12, float(gains_p.sum()))
            gmap_p = {f: float(g) / tot_gp for f, g in zip(lr_names, gains_p)}
            gain_by_group_s42["parallel_lr_standalone"] = {
                "A_periodicity": round(sum(gmap_p[lr_names[i]] for i in groups["A_periodicity"]), 4),
                "B_delayed_cause": round(sum(gmap_p[lr_names[i]] for i in groups["B_delayed_cause"]), 4),
                "C_multihop_graph": round(sum(gmap_p[lr_names[i]] for i in groups["C_multihop_graph"]), 4),
            }
            top_feats_s42["parallel_lr_standalone"] = sorted(
                [[f, round(v, 4)] for f, v in gmap_p.items()], key=lambda x: -x[1]
            )[:10]
        del bst_par; gc.collect()

        w2, p_par_2 = tune_2way_logit_fusion(p_base, p_par, y_cal, L.CAL_S, L.CAL_E)
        par_w2_list.append(w2)
        runs["parallel_lgbm_plus_lr"].append(p_par_2)
        log(f"  parallel_lr        s{seed}: standalone PR={average_precision_score(y_te, p_par[te_mask]):.4f} | fused w={w2:.2f}, Test PR={average_precision_score(y_te, p_par_2[te_mask]):.4f}")

        # (e) Integration with K=20 GRU + CalmPeriodGuard
        pg = k20_gnn_runs[idx_s]

        # Main model reference: p_lgbm_ref + k20_fus + guard (matching RG-80)
        g_main = BS.CalmPeriodGuard(cfg).fit(p_lgbm_ref[L.CAL_S:L.CAL_E], k20_fus_runs[idx_s][L.CAL_S:L.CAL_E])
        s_main = g_main.score(p_lgbm_ref[L.CAL_S:L.TE_E], k20_fus_runs[idx_s][L.CAL_S:L.TE_E])
        guard_val_runs["main_k20_guard"].append(s_main[:cal_len])
        guard_te_runs["main_k20_guard"].append(s_main[cal_len:])

        # Sequential Stage-2 ABC + K=20 GRU (no guard vs with guard)
        p_s2_abc = runs["stage2_resid_ABC"][-1]
        w_sk, p_seq_k20 = tune_2way_logit_fusion(p_s2_abc, pg, y_cal, L.CAL_S, L.CAL_E)
        seq_wk20_list.append(w_sk)
        runs["stage2_resid_ABC_plus_k20_noguard"].append(p_seq_k20)

        g_seq = BS.CalmPeriodGuard(cfg).fit(p_s2_abc[L.CAL_S:L.CAL_E], p_seq_k20[L.CAL_S:L.CAL_E])
        s_seq = g_seq.score(p_s2_abc[L.CAL_S:L.TE_E], p_seq_k20[L.CAL_S:L.TE_E])
        guard_val_runs["stage2_resid_ABC_plus_k20_guard"].append(s_seq[:cal_len])
        guard_te_runs["stage2_resid_ABC_plus_k20_guard"].append(s_seq[cal_len:])

        # Parallel 4th Engine (Causal LightGBM + Standalone LR + K=20 GRU): no guard vs with guard
        w3, p_par_3 = tune_3way_logit_fusion(p_base, p_par, pg, y_cal, L.CAL_S, L.CAL_E)
        par_w3_list.append(list(w3))
        runs["parallel_4engine_k20_noguard"].append(p_par_3)

        g_par = BS.CalmPeriodGuard(cfg).fit(p_par_2[L.CAL_S:L.CAL_E], p_par_3[L.CAL_S:L.CAL_E])
        s_par = g_par.score(p_par_2[L.CAL_S:L.TE_E], p_par_3[L.CAL_S:L.TE_E])
        guard_val_runs["parallel_4engine_k20_guard"].append(s_par[:cal_len])
        guard_te_runs["parallel_4engine_k20_guard"].append(s_par[cal_len:])

        if idx_s == 0:
            probes = [100, cal_len // 2, cal_len + 100, cal_len + (L.TE_E - L.TE_S) // 2, len(s_seq) - 10]
            gate2_seq = BS.verify_guard_causality(g_seq, p_s2_abc[L.CAL_S:L.TE_E], p_seq_k20[L.CAL_S:L.TE_E], probes)
            gate2_par = BS.verify_guard_causality(g_par, p_par_2[L.CAL_S:L.TE_E], p_par_3[L.CAL_S:L.TE_E], probes)
            assert gate2_seq["gate2_pass"] and gate2_par["gate2_pass"]

        log(f"  Seed {seed} finished in {time.time()-ts:.1f}s")

    # 5. Evaluate all IEEE-CIS models in bank terms
    def ev(s_list, v_runs, t_runs):
        return BS.score_model_seeds(
            s_list, v_runs, t_runs, y_te, calm_mask, peak_mask,
            lgbm_ref_overall_fa, lgbm_ref_calm_fa,
        )

    models: Dict[str, dict] = {
        "lgbm_scorecard_ref": ev([17], [p_lgbm_ref[cal_mask]], [p_lgbm_ref[te_mask]]),
    }
    for k, rlist in runs.items():
        models[k] = ev(SEEDS, [p[cal_mask] for p in rlist], [p[te_mask] for p in rlist])
    for k in guard_val_runs:
        models[k] = ev(SEEDS, guard_val_runs[k], guard_te_runs[k])

    wins = {
        "stage2_ABC_vs_base3_top5": BS.count_seed_wins(models["stage2_resid_ABC"], models["lgbm_base_3seed"], "top5_frauds_caught", True),
        "stage2_ABC_vs_base3_prauc": BS.count_seed_wins(models["stage2_resid_ABC"], models["lgbm_base_3seed"], "pr_auc", True),
        "parallel_2way_vs_base3_top5": BS.count_seed_wins(models["parallel_lgbm_plus_lr"], models["lgbm_base_3seed"], "top5_frauds_caught", True),
        "parallel_2way_vs_base3_prauc": BS.count_seed_wins(models["parallel_lgbm_plus_lr"], models["lgbm_base_3seed"], "pr_auc", True),
        "stage1_flat_vs_base3_top5": BS.count_seed_wins(models["stage1_flat_ABC"], models["lgbm_base_3seed"], "top5_frauds_caught", True),
        "stage2_ABC_guard_vs_main_top5": BS.count_seed_wins(models["stage2_resid_ABC_plus_k20_guard"], models["main_k20_guard"], "top5_frauds_caught", True),
        "parallel_4eng_guard_vs_main_top5": BS.count_seed_wins(models["parallel_4engine_k20_guard"], models["main_k20_guard"], "top5_frauds_caught", True),
        "seq_vs_par_top5": BS.count_seed_wins(models["stage2_resid_ABC"], models["parallel_lgbm_plus_lr"], "top5_frauds_caught", True),
    }

    out = {
        "dataset": "IEEE-CIS",
        "elapsed_sec": round(time.time() - t0, 1),
        "seeds": SEEDS,
        "leak_gates": {
            "gate1f_features": gate1f,
            "gate2_guard_sequential": gate2_seq,
            "gate2_guard_parallel": gate2_par,
        },
        "tuned_val_params": {
            "stage2_resid_ABC_alphas": alphas_abc,
            "parallel_lgbm_plus_lr_weights": par_w2_list,
            "parallel_4engine_3way_weights": par_w3_list,
            "stage2_k20_fusion_weights": seq_wk20_list,
        },
        "feature_importance_s42": {
            "gain_by_group": gain_by_group_s42,
            "top_features": top_feats_s42,
        },
        "models": models,
        "seed_wins": wins,
    }
    (OUT / "ieee_longrange_results.json").write_text(json.dumps(out, indent=2))

    log("\n=== IEEE-CIS BANK-TERMS SUMMARY (3 seeds: 42-44, Top-5% = 4,429 alerts) ===")
    for name, m in models.items():
        s = m["summary"]
        log(
            f"{name:34s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}]"
            f" | /100={s['top5_frauds_per_100_alerts']['mean']:5.2f}"
            f" | AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.2f}"
            f" | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:5.2f}"
            f" | @LGBM_AllFA={s['frauds_caught_at_lgbm_overall_fa']['mean']:6.1f}"
            f" | PR-AUC={s['pr_auc']['mean']:.4f}"
        )
    log("Wins:", wins)
    log("Gain by group (s42):", gain_by_group_s42)


if __name__ == "__main__":
    main()
