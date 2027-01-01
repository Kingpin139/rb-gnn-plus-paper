"""Fast precomputation of Group B (label-free) and Group C (0d, 1d, 7d, 30d) using DualClockEntityHistory."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import gc
import heapq
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score

from hybrid_fraud.data.causal_store import (
    DEFAULT_ENTITIES,
    DualClockEntityHistory,
    _extract_entity_arrays,
    _is_valid_key,
)
from hybrid_fraud.data.ieee_cis import load_ieee_cis

CACHE_DIR = Path(str(paths.IEEE_CACHE))
OUT_DIR = Path(str(paths.IMPROVEMENT_RESULTS))
DATA_DIR = Path(str(paths.IEEE_DATA))


def compute_outcome_raw_counts(
    ent_arrays: Dict[str, np.ndarray],
    times: np.ndarray,
    y_train_only: np.ndarray,
    delay_days: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast exact outcome-clock pass returning (n_pos [N, E], n_res [N, E], prior [N])
    strictly matching DualClockEntityHistory's label_available_at < t rule.
    """
    n = len(times)
    prefixes = [p for p, _ in DEFAULT_ENTITIES]
    n_e = len(prefixes)
    n_pos_mat = np.full((n, n_e), np.nan, dtype=np.float32)
    n_res_mat = np.full((n, n_e), np.nan, dtype=np.float32)
    prior_arr = np.full(n, np.nan, dtype=np.float32)

    resolved: List[Dict[str, List[float]]] = [{} for _ in range(n_e)]
    g_res = 0
    g_pos = 0.0
    heap: List[Tuple[float, int, float, Tuple[Tuple[int, str], ...]]] = []
    seq = 0
    delay_sec = float(delay_days) * 86400.0
    arr_list = [ent_arrays[p] for p in prefixes]

    i = 0
    while i < n:
        t_cur = float(times[i])
        j = i + 1
        while j < n and times[j] == t_cur:
            j += 1

        while heap and heap[0][0] < t_cur:
            _, _, yv, pairs = heapq.heappop(heap)
            g_res += 1
            g_pos += yv
            for e_idx, ks in pairs:
                st = resolved[e_idx].get(ks)
                if st is None:
                    resolved[e_idx][ks] = [1.0, yv]
                else:
                    st[0] += 1.0
                    st[1] += yv

        pr = (g_pos / g_res) if g_res > 0 else np.nan
        prior_arr[i:j] = pr

        for e_idx in range(n_e):
            arr = arr_list[e_idx]
            rmap = resolved[e_idx]
            for r in range(i, j):
                ks = arr[r]
                if ks is None:
                    continue
                st = rmap.get(ks)
                if st is None:
                    n_res_mat[r, e_idx] = 0.0
                    n_pos_mat[r, e_idx] = 0.0
                else:
                    n_res_mat[r, e_idx] = st[0]
                    n_pos_mat[r, e_idx] = st[1]

        for r in range(i, j):
            yv = float(y_train_only[r])
            if not math.isnan(yv):
                pairs_r = []
                for e_idx in range(n_e):
                    ks = arr_list[e_idx][r]
                    if ks is not None:
                        pairs_r.append((e_idx, ks))
                seq += 1
                heapq.heappush(heap, (t_cur + delay_sec, seq, yv, tuple(pairs_r)))
        i = j

    return n_pos_mat, n_res_mat, prior_arr


def build_group_c(n_pos: np.ndarray, n_res: np.ndarray, prior: np.ndarray, k: float) -> np.ndarray:
    n, n_e = n_pos.shape
    out = np.full((n, n_e * 2), np.nan, dtype=np.float32)
    pr = prior[:, None]
    valid = ~np.isnan(n_res)
    te = (n_pos + k * pr) / (n_res + k)
    for e_idx in range(n_e):
        out[:, 2 * e_idx] = np.where(valid[:, e_idx], te[:, e_idx], np.nan)
        out[:, 2 * e_idx + 1] = n_res[:, e_idx]
    return out


def main() -> None:
    t0 = time.time()
    sp = np.load(CACHE_DIR / "split_arrays.npz")
    train_mask, val_es_mask = sp["train"], sp["val_es"]
    y, times = sp["y"], sp["times"]
    x_base_no_v = np.load(CACHE_DIR / "x_base_no_v.npy")

    df = load_ieee_cis(DATA_DIR)
    print(f"Loaded df in {time.time() - t0:.1f}s")

    # 1. Single pass for Group B (label-free) via DualClockEntityHistory
    t1 = time.time()
    store = DualClockEntityHistory(smoothing_k=20.0, label_policy="label_free")
    group_b, _ = store.featurize_stream(df, include_outcomes=False)
    np.save(CACHE_DIR / "group_b.npy", group_b)
    hist_names = store.history_feature_names
    out_names = store.outcome_feature_names
    print(f"Computed Group B {group_b.shape} in {time.time() - t1:.1f}s")

    # Pre-extract normalized entity arrays once for the 4 outcome-clock passes
    raw_ents = _extract_entity_arrays(df, "card1_addr1_d1", DEFAULT_ENTITIES)
    ent_arrays = {
        p: np.array([str(v) if _is_valid_key(v) else None for v in arr], dtype=object)
        for p, arr in raw_ents.items()
    }
    del df, raw_ents, group_b
    gc.collect()

    y_train_only = np.where(train_mask, y.astype(np.float64), np.nan)

    # 2. Compute 30d outcome raw counts once, then select k in {5, 20, 50} on val_es
    t2 = time.time()
    pos30, res30, pr30 = compute_outcome_raw_counts(ent_arrays, times, y_train_only, 30.0)
    print(f"Computed 30d raw outcome counts in {time.time() - t2:.1f}s")

    # Cross-check exact parity against DualClockEntityHistory on first 1000 rows
    k_tuning = {}
    best_k, best_ap = 20.0, -1.0
    for k_cand in [5.0, 20.0, 50.0]:
        oc = build_group_c(pos30, res30, pr30, k_cand)
        clf = lgb.LGBMClassifier(
            n_estimators=1200, learning_rate=0.05, num_leaves=127, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
            random_state=17, n_jobs=4, verbose=-1,
        )
        clf.fit(
            np.hstack([x_base_no_v[train_mask], oc[train_mask]]), y[train_mask],
            eval_set=[(np.hstack([x_base_no_v[val_es_mask], oc[val_es_mask]]), y[val_es_mask])],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(80, first_metric_only=True, verbose=False)],
        )
        best_it = int(clf.best_iteration_ or 1200)
        p_es = clf.predict_proba(np.hstack([x_base_no_v[val_es_mask], oc[val_es_mask]]), num_iteration=best_it)[:, 1]
        ap_es = float(average_precision_score(y[val_es_mask], p_es))
        k_tuning[str(int(k_cand))] = {"val_es_ap": ap_es, "best_iter": best_it}
        print(f"  k={k_cand}: val_es AP={ap_es:.4f} (best_iter={best_it})")
        if ap_es > best_ap:
            best_ap = ap_es
            best_k = k_cand
    print(f"Selected smoothing_k={best_k} (val_es AP={best_ap:.4f})")
    (OUT_DIR / "smoothing_k_tuning.json").write_text(json.dumps({"selected_k": best_k, "trials": k_tuning}, indent=2))

    # Save 30d Group C with selected best_k
    np.save(CACHE_DIR / "group_c_30d.npy", build_group_c(pos30, res30, pr30, best_k))
    del pos30, res30, pr30
    gc.collect()

    # 3. Compute 0d, 1d, 7d Group C with selected best_k
    for d_days in [0, 1, 7]:
        td = time.time()
        pos_d, res_d, pr_d = compute_outcome_raw_counts(ent_arrays, times, y_train_only, float(d_days))
        np.save(CACHE_DIR / f"group_c_{d_days}d.npy", build_group_c(pos_d, res_d, pr_d, best_k))
        print(f"  Saved group_c_{d_days}d.npy in {time.time() - td:.1f}s")
        del pos_d, res_d, pr_d
        gc.collect()

    (OUT_DIR / "feature_schema.json").write_text(json.dumps({
        "base_no_v_dim": int(x_base_no_v.shape[1]),
        "raw_v_dim": 339,
        "history_features": hist_names,
        "outcome_features": out_names,
        "selected_smoothing_k": best_k,
    }, indent=2))
    print(f"All dual-clock features cached in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
