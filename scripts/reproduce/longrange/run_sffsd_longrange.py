#!/usr/bin/env python3
"""RG-82: Long-Range Dependency Layer (T-GRAB A/B/C) on S-FFSD (10 seeds: 42-51).

Compares head-to-head:
  - Baselines: Causal LightGBM (scorecard ref & 10-seed), Main Model (K=20 GRU + CalmPeriodGuard)
  - Stage-1 Flat: Causal + A+B+C in one LightGBM
  - Sequential Complementary Stage-2 Layer: LightGBM residual boosting (init_score = chronological OOF causal logit)
    for A-only, B-only, C-only, ABC, plus ABC + K=20 GRU (without and with CalmPeriodGuard)
  - Parallel 4th Engine: standalone Long-Range LightGBM (trained ONLY on A+B+C), fused in parallel
    with Causal LightGBM and K=20 GRU via validation-tuned logit fusion (without and with CalmPeriodGuard)

All tuning strictly on validation. Leak Gate 1F (feature causality & label delay) and
Leak Gate 2 (guard causality) verified before reporting.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(paths.SFFSD_LIB_DIR))
sys.path.insert(0, str(paths.SCORECARD_DIR))
sys.path.insert(0, str(paths.LONGRANGE_DIR))

import run_sffsd_ablation as base  # noqa: E402
import bank_scorer as BS  # noqa: E402
import sffsd_longrange_features as LRF  # noqa: E402

OUT = Path(str(paths.LONGRANGE_DIR))
OUT.mkdir(parents=True, exist_ok=True)
R76 = Path(str(paths.TGRAB_RESULTS))
LGBM_REF_PATH = Path(str(paths.IMPROVEMENT_RESULTS) + "/sffsd_gated_gnn_residual_preds.npz")
SEEDS = list(range(42, 52))
THREADS = 8


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def train_lgbm_binary(X_tr, y_tr, X_va, y_va, seed: int, init_tr=None, init_va=None, lr=0.04, num_leaves=31):
    pos = max(1, int(y_tr.sum()))
    neg = max(1, int((y_tr == 0).sum()))
    params = {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": THREADS,
        "verbose": -1,
        "seed": seed,
    }
    if init_tr is None:
        params["scale_pos_weight"] = neg / pos
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=init_tr)
    dva = lgb.Dataset(X_va, label=y_va, init_score=init_va, reference=dtr)
    bst = lgb.train(
        params,
        dtr,
        num_boost_round=500,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    return bst


def build_chronological_oof_causal(X_causal: np.ndarray, labels: np.ndarray, tr_end: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Expanding-window chronological OOF causal logits on [B1..B4] inside train [0, tr_end).
    Returns (oof_logits_full_len, oof_valid_mask) where oof_valid_mask is True on labeled train rows in B1..B4.
    """
    n = len(labels)
    cuts = [int(round(tr_end * i / 5)) for i in range(6)]
    oof_logits = np.zeros(n, dtype=np.float64)
    oof_mask = np.zeros(n, dtype=bool)
    for b in range(1, 5):
        s_tr, e_tr = 0, cuts[b]
        s_pr, e_pr = cuts[b], cuts[b + 1]
        tr_idx = np.where(labels[s_tr:e_tr] < 2)[0]
        # Use last 20% of expanding train as internal early-stop val (strictly chronological)
        split_es = int(len(tr_idx) * 0.8)
        idx_fit = tr_idx[:split_es]
        idx_es = tr_idx[split_es:]
        bst = train_lgbm_binary(
            X_causal[idx_fit], labels[idx_fit],
            X_causal[idx_es], labels[idx_es],
            seed=seed + 100 * b,
        )
        raw_pred = bst.predict(X_causal[s_pr:e_pr], num_iteration=bst.best_iteration, raw_score=True)
        oof_logits[s_pr:e_pr] = raw_pred
        lab_pr = labels[s_pr:e_pr] < 2
        oof_mask[s_pr:e_pr] = lab_pr
    return oof_logits, oof_mask


def tune_2way_logit_fusion(p1: np.ndarray, p2: np.ndarray, y_va: np.ndarray, va_mask: np.ndarray) -> Tuple[float, np.ndarray]:
    z1, z2 = logit(p1), logit(p2)
    best_w, best_ap = 0.0, -1.0
    for w in np.linspace(0.0, 1.0, 41):
        sc = (1.0 - w) * z1[va_mask] + w * z2[va_mask]
        ap = float(average_precision_score(y_va, sc))
        if ap > best_ap:
            best_ap = ap
            best_w = float(w)
    return best_w, sigmoid((1.0 - best_w) * z1 + best_w * z2)


def tune_3way_logit_fusion(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, y_va: np.ndarray, va_mask: np.ndarray
) -> Tuple[Tuple[float, float, float], np.ndarray]:
    z1, z2, z3 = logit(p1), logit(p2), logit(p3)
    best_w, best_ap = (1.0, 0.0, 0.0), -1.0
    grid = np.linspace(0.0, 1.0, 21)
    for w2 in grid:
        for w3 in grid:
            w1 = 1.0 - w2 - w3
            if w1 < -1e-9:
                continue
            w1 = max(0.0, w1)
            sc = w1 * z1[va_mask] + w2 * z2[va_mask] + w3 * z3[va_mask]
            ap = float(average_precision_score(y_va, sc))
            if ap > best_ap:
                best_ap = ap
                best_w = (float(w1), float(w2), float(w3))
    w1, w2, w3 = best_w
    return best_w, sigmoid(w1 * z1 + w2 * z2 + w3 * z3)


def tune_residual_alpha(z_base: np.ndarray, delta: np.ndarray, y_va: np.ndarray, va_mask: np.ndarray) -> Tuple[float, np.ndarray]:
    best_a, best_ap = 0.0, -1.0
    for a in np.linspace(0.0, 1.5, 31):
        sc = z_base[va_mask] + a * delta[va_mask]
        ap = float(average_precision_score(y_va, sc))
        if ap > best_ap:
            best_ap = ap
            best_a = float(a)
    return best_a, sigmoid(z_base + best_a * delta)


def main():
    t0 = time.time()
    log("=== RG-82 S-FFSD: Long-Range Dependency Layer (Sequential vs Parallel 4th Engine) ===")
    df = pd.read_csv(str(paths.SFFSD_DATA) + "/S-FFSD.csv").sort_values("Time", kind="mergesort").reset_index(drop=True)
    times = df["Time"].to_numpy(dtype=np.float64)
    labels = df["Labels"].to_numpy(dtype=np.int64)
    n = len(df)
    tr_end, va_end = 46728, 62304

    tr_lab = (np.arange(n) < tr_end) & (labels < 2)
    va_all = (np.arange(n) >= tr_end) & (np.arange(n) < va_end)
    te_all = np.arange(n) >= va_end
    va_lab = va_all & (labels < 2)
    te_lab = te_all & (labels < 2)

    y_va = labels[va_lab]
    y_te = labels[te_lab]
    t_te = times[te_lab]

    calm_mask = (t_te >= 72039.0) & (t_te <= 77880.0)
    peak_mask = (t_te >= 68145.0) & (t_te < 70092.0)

    # 1. Existing causal features (exact run_sffsd_ablation.py)
    feat_df, tab_cols, causal_cols, _ = base.extract_sffsd_features(df, train_end_idx=tr_end)
    base_cols = tab_cols + causal_cols
    X_causal = feat_df[base_cols].to_numpy(dtype=np.float32)

    # 2. Extract Long-Range A/B/C features + verify Leak Gate 1F
    tf = time.time()
    X_lr, lr_names, groups, _ = LRF.compute_sffsd_longrange_features(df, train_end=tr_end, label_delay=1000.0)
    log(f"Extracted {X_lr.shape[1]} long-range features (A={len(groups['A_periodicity'])}, "
        f"B={len(groups['B_delayed_cause'])}, C={len(groups['C_multihop_graph'])}) in {time.time()-tf:.1f}s")

    tg = time.time()
    gate1f = LRF.verify_sffsd_causality(df, X_lr, train_end=tr_end, label_delay=1000.0, probe_idx=va_end)
    log(f"Leak Gate 1F in {time.time()-tg:.1f}s: {gate1f}")
    assert gate1f["gate1f_pass"], f"Leak Gate 1F FAILED: {gate1f}"

    X_flat = np.hstack([X_causal, X_lr]).astype(np.float32)

    # Load cached scorecard reference LightGBM & 10-seed GRU K=20
    p_lgbm_ref = np.load(LGBM_REF_PATH)["p_lgbm"].astype(np.float64)
    gru_k20_runs = [np.load(R76 / "preds_sweep.npz")["gru_k20"][i].astype(np.float64) for i in range(10)]

    th_ref = float(np.quantile(p_lgbm_ref[va_lab], 0.95))
    al_ref = p_lgbm_ref[te_lab] >= th_ref
    lgbm_overall_fa = int((al_ref & (y_te == 0)).sum())
    lgbm_calm_fa = int((al_ref[calm_mask] & (y_te[calm_mask] == 0)).sum())

    # 3. Run 10 seeds (42-51)
    runs: Dict[str, List[np.ndarray]] = {
        "lgbm_causal_10seed": [],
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

    cfg = BS.CalmGuardConfig(enabled=True, gru_history_k=20, window_size=200,
                             val_score_quantile=0.95, wave_quantile_lo=0.85, wave_quantile_hi=0.98)
    va_len = va_end - tr_end
    va_lab_sub = labels[tr_end:va_end] < 2
    te_lab_sub = labels[va_end:] < 2

    alphas_abc = []
    par_w_2way = []
    par_w_3way = []
    seq_w_k20 = []
    gain_by_group_s42: Dict[str, Dict[str, float]] = {}
    top_feats_s42: Dict[str, List] = {}
    gate2_seq = None
    gate2_par = None

    for idx_s, seed in enumerate(SEEDS):
        ts = time.time()
        # (a) Stage-1 Causal LightGBM
        bst_base = train_lgbm_binary(X_causal[tr_lab], labels[tr_lab], X_causal[va_lab], y_va, seed=seed)
        z_base = bst_base.predict(X_causal, num_iteration=bst_base.best_iteration, raw_score=True)
        p_base = sigmoid(z_base)
        runs["lgbm_causal_10seed"].append(p_base)

        # (b) Stage-1 Flat (Causal + A+B+C)
        bst_flat = train_lgbm_binary(X_flat[tr_lab], labels[tr_lab], X_flat[va_lab], y_va, seed=seed)
        p_flat = bst_flat.predict(X_flat, num_iteration=bst_flat.best_iteration)
        runs["stage1_flat_ABC"].append(p_flat)

        # (c) Chronological expanding-window OOF causal logits for Stage-2 Residual training
        oof_z, oof_mask = build_chronological_oof_causal(X_causal, labels, tr_end, seed=seed)

        # (d) Sequential Complementary Stage-2 Residual models: A, B, C, ABC
        # Input to Stage-2 = selected long-range features + Stage-1 causal logit (so trees can target borderline/uncertain cases)
        for tag, col_idx in [
            ("stage2_resid_A", groups["A_periodicity"]),
            ("stage2_resid_B", groups["B_delayed_cause"]),
            ("stage2_resid_C", groups["C_multihop_graph"]),
            ("stage2_resid_ABC", list(range(X_lr.shape[1]))),
        ]:
            X_s2_tr = np.column_stack([X_lr[oof_mask][:, col_idx], oof_z[oof_mask]]).astype(np.float32)
            X_s2_va = np.column_stack([X_lr[va_lab][:, col_idx], z_base[va_lab]]).astype(np.float32)
            X_s2_all = np.column_stack([X_lr[:, col_idx], z_base]).astype(np.float32)

            bst_s2 = train_lgbm_binary(
                X_s2_tr, labels[oof_mask],
                X_s2_va, y_va,
                seed=seed + 500,
                init_tr=oof_z[oof_mask],
                init_va=z_base[va_lab],
                lr=0.03,
                num_leaves=15,
            )
            delta = bst_s2.predict(X_s2_all, num_iteration=bst_s2.best_iteration, raw_score=True)
            alpha, p_s2 = tune_residual_alpha(z_base, delta, y_va, va_lab)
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

        # (e) Parallel 4th Engine: standalone Long-Range LightGBM trained ONLY on A+B+C
        bst_par = train_lgbm_binary(X_lr[tr_lab], labels[tr_lab], X_lr[va_lab], y_va, seed=seed + 900)
        p_par = bst_par.predict(X_lr, num_iteration=bst_par.best_iteration)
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

        w_2, p_par_2 = tune_2way_logit_fusion(p_base, p_par, y_va, va_lab)
        par_w_2way.append(w_2)
        runs["parallel_lgbm_plus_lr"].append(p_par_2)

        # (f) Integration with existing K=20 GRU + CalmPeriodGuard
        pg = gru_k20_runs[idx_s]

        # Main baseline: p_lgbm_ref + gru_k20 + guard
        g_main = BS.CalmPeriodGuard(cfg).fit(p_lgbm_ref[tr_end:va_end], pg[tr_end:va_end], val_labeled_mask=va_lab_sub)
        s_main = g_main.score(p_lgbm_ref[tr_end:], pg[tr_end:])
        guard_val_runs["main_k20_guard"].append(s_main[:va_len][va_lab_sub])
        guard_te_runs["main_k20_guard"].append(s_main[va_len:][te_lab_sub])

        # Sequential Stage-2 ABC + K=20 GRU (no guard vs with guard)
        p_s2_abc = runs["stage2_resid_ABC"][-1]
        w_sk, p_seq_k20 = tune_2way_logit_fusion(p_s2_abc, pg, y_va, va_lab)
        seq_w_k20.append(w_sk)
        runs["stage2_resid_ABC_plus_k20_noguard"].append(p_seq_k20)

        g_seq = BS.CalmPeriodGuard(cfg).fit(p_s2_abc[tr_end:va_end], pg[tr_end:va_end], val_labeled_mask=va_lab_sub)
        s_seq = g_seq.score(p_s2_abc[tr_end:], pg[tr_end:])
        guard_val_runs["stage2_resid_ABC_plus_k20_guard"].append(s_seq[:va_len][va_lab_sub])
        guard_te_runs["stage2_resid_ABC_plus_k20_guard"].append(s_seq[va_len:][te_lab_sub])

        # Parallel 4th Engine (Causal LightGBM + Standalone LR + K=20 GRU): no guard vs with guard
        w3, p_par_3 = tune_3way_logit_fusion(p_base, p_par, pg, y_va, va_lab)
        par_w_3way.append(list(w3))
        runs["parallel_4engine_k20_noguard"].append(p_par_3)

        # Guard for Parallel 4th Engine: calm base = parallel_lgbm_plus_lr, wave engine = gru_k20
        g_par = BS.CalmPeriodGuard(cfg).fit(p_par_2[tr_end:va_end], pg[tr_end:va_end], val_labeled_mask=va_lab_sub)
        s_par = g_par.score(p_par_2[tr_end:], pg[tr_end:])
        guard_val_runs["parallel_4engine_k20_guard"].append(s_par[:va_len][va_lab_sub])
        guard_te_runs["parallel_4engine_k20_guard"].append(s_par[va_len:][te_lab_sub])

        if idx_s == 0:
            probes = [500, 3000, va_len + 500, va_len + 3000, va_len + 8000]
            gate2_seq = BS.verify_guard_causality(g_seq, p_s2_abc[tr_end:], pg[tr_end:], probes)
            gate2_par = BS.verify_guard_causality(g_par, p_par_2[tr_end:], pg[tr_end:], probes)
            assert gate2_seq["gate2_pass"] and gate2_par["gate2_pass"]

        log(f"  Seed {seed} done in {time.time()-ts:.1f}s | alpha={alphas_abc[-1]:.2f} | par_w2={w_2:.2f} | par_w3={w3}")

    # 4. Score all models with exact RG-80 bank_scorer
    def ev(s_list, v_runs, t_runs):
        return BS.score_model_seeds(s_list, v_runs, t_runs, y_te, calm_mask, peak_mask, lgbm_overall_fa, lgbm_calm_fa)

    models: Dict[str, dict] = {
        "lgbm_causal_ref": ev([42], [p_lgbm_ref[va_lab]], [p_lgbm_ref[te_lab]]),
    }
    for k, rlist in runs.items():
        models[k] = ev(SEEDS, [p[va_lab] for p in rlist], [p[te_lab] for p in rlist])
    for k in guard_val_runs:
        models[k] = ev(SEEDS, guard_val_runs[k], guard_te_runs[k])

    wins = {
        "stage2_ABC_vs_lgbm10_top5": BS.count_seed_wins(models["stage2_resid_ABC"], models["lgbm_causal_10seed"], "top5_frauds_caught", True),
        "stage2_ABC_vs_lgbm10_prauc": BS.count_seed_wins(models["stage2_resid_ABC"], models["lgbm_causal_10seed"], "pr_auc", True),
        "parallel_2way_vs_lgbm10_top5": BS.count_seed_wins(models["parallel_lgbm_plus_lr"], models["lgbm_causal_10seed"], "top5_frauds_caught", True),
        "stage2_ABC_guard_vs_main_top5": BS.count_seed_wins(models["stage2_resid_ABC_plus_k20_guard"], models["main_k20_guard"], "top5_frauds_caught", True),
        "stage2_ABC_guard_vs_main_prauc": BS.count_seed_wins(models["stage2_resid_ABC_plus_k20_guard"], models["main_k20_guard"], "pr_auc", True),
        "parallel_4eng_guard_vs_main_top5": BS.count_seed_wins(models["parallel_4engine_k20_guard"], models["main_k20_guard"], "top5_frauds_caught", True),
        "parallel_4eng_guard_vs_main_prauc": BS.count_seed_wins(models["parallel_4engine_k20_guard"], models["main_k20_guard"], "pr_auc", True),
        "seq_guard_vs_par_guard_top5": BS.count_seed_wins(models["stage2_resid_ABC_plus_k20_guard"], models["parallel_4engine_k20_guard"], "top5_frauds_caught", True),
    }

    out = {
        "dataset": "S-FFSD",
        "elapsed_sec": round(time.time() - t0, 1),
        "seeds": SEEDS,
        "leak_gates": {
            "gate1f_features": gate1f,
            "gate2_guard_sequential": gate2_seq,
            "gate2_guard_parallel": gate2_par,
        },
        "tuned_val_params": {
            "stage2_resid_ABC_alphas": alphas_abc,
            "parallel_lgbm_plus_lr_weights": par_w_2way,
            "parallel_4engine_3way_weights": par_w_3way,
            "stage2_k20_fusion_weights": seq_w_k20,
        },
        "feature_importance_s42": {
            "gain_by_group": gain_by_group_s42,
            "top_features": top_feats_s42,
        },
        "models": models,
        "seed_wins": wins,
    }
    (OUT / "sffsd_longrange_results.json").write_text(json.dumps(out, indent=2))

    log("\n=== S-FFSD BANK-TERMS SUMMARY (10 seeds: 42-51, Top-5% = 308 alerts) ===")
    for name, m in models.items():
        s = m["summary"]
        log(
            f"{name:34s} | Top5={s['top5_frauds_caught']['mean']:6.1f} [{s['top5_frauds_caught']['min']:.0f}-{s['top5_frauds_caught']['max']:.0f}]"
            f" | /100={s['top5_frauds_per_100_alerts']['mean']:5.1f}"
            f" | AllFA/1k={s['overall_fa_per_1k_normal']['mean']:5.1f}"
            f" | CalmFA/1k={s['calm_fa_per_1k_normal']['mean']:5.1f}"
            f" | @LGBM_CalmFA={s['frauds_caught_at_lgbm_calm_fa']['mean']:6.1f}"
            f" | PR-AUC={s['pr_auc']['mean']:.4f}"
        )
    log("Wins:", wins)
    log("Gain by group (s42):", gain_by_group_s42)


if __name__ == "__main__":
    main()
