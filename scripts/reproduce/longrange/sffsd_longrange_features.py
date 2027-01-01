#!/usr/bin/env python3
"""RG-82: Strictly past-only Long-Range Dependency Features (T-GRAB A/B/C) for S-FFSD.

Strictly causal running prior + strict label delay D=1000 AND train-only labels (j < train_end).
Uses bounded neighbor lists (cap 30) so 77,881 rows run in ~2-3s.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def compute_sffsd_longrange_features(
    df: pd.DataFrame,
    train_end: int = 46728,
    label_delay: float = 1000.0,
) -> Tuple[np.ndarray, List[str], Dict[str, List[int]], List[bool]]:
    n = len(df)
    times = df["Time"].to_numpy(dtype=np.float64)
    assert np.all(np.diff(times) >= 0), "S-FFSD must be chronologically sorted"

    amounts = df["Amount"].to_numpy(dtype=np.float64)
    sources = df["Source"].astype(str).to_numpy()
    targets = df["Target"].astype(str).to_numpy()
    locs = df["Location"].astype(str).to_numpy()
    types = df["Type"].astype(str).to_numpy()
    labels = df["Labels"].to_numpy(dtype=np.int64)

    # Strictly causal running prior (updated ONLY as delayed train labels resolve!)
    prior = 0.15
    tot_pos = 0
    tot_lbl = 0
    k_sm = 10.0

    group_a_names = [
        "A_src_dt_mean_log", "A_src_dt_std_log", "A_src_dt_cv", "A_src_dt_z", "A_src_dt_exp_actual_ratio",
        "A_tgt_dt_cv", "A_tgt_dt_z",
        "A_src_cyc1000_align", "A_src_cyc1000_conc", "A_src_cyc1000_break",
        "A_src_cyc5000_align", "A_src_cyc5000_break",
        "A_src_amt_z", "A_src_amt_repeat_rate", "A_src_loc_surprise", "A_src_type_surprise",
    ]
    group_b_names = [
        "B_src_small_probe_cnt_100_5000", "B_src_amt_over_min_100_5000", "B_src_dt_since_small_probe",
        "B_src_acct_age_log", "B_src_dormancy_wakeup",
        "B_src_past_tgt_max_fr_del", "B_src_past_tgt_mean_fr_del", "B_src_past_loc_max_fr_del",
        "B_tgt_past_src_max_fr_del", "B_tgt_past_src_mean_fr_del",
        "B_src_dt_first_risky_tgt_log", "B_src_n_risky_tgts_del",
    ]
    group_c_names = [
        "C_src_2hop_tgt_src_fr_mean", "C_src_2hop_tgt_src_fr_max",
        "C_tgt_2hop_src_tgt_fr_mean", "C_tgt_2hop_src_tgt_fr_max",
        "C_src_3hop_risk_mean", "C_src_3hop_risk_max", "C_tgt_3hop_risk_mean",
        "C_src_2hop_deg_mean_log", "C_src_2hop_deg_max_log", "C_tgt_2hop_deg_mean_log",
        "C_cur_tgt_2hop_src_fr", "C_cur_loc_2hop_src_fr",
    ]

    names = group_a_names + group_b_names + group_c_names
    n_a, n_b, n_c = len(group_a_names), len(group_b_names), len(group_c_names)
    groups = {
        "A_periodicity": list(range(0, n_a)),
        "B_delayed_cause": list(range(n_a, n_a + n_b)),
        "C_multihop_graph": list(range(n_a + n_b, n_a + n_b + n_c)),
    }
    is_pure = [False] * len(names)
    X = np.zeros((n, len(names)), dtype=np.float32)

    src_cnt = defaultdict(int)
    src_last_t: Dict[str, float] = {}
    src_first_t: Dict[str, float] = {}
    src_dt_n = defaultdict(int); src_dt_m = defaultdict(float); src_dt_m2 = defaultdict(float)

    tgt_cnt = defaultdict(int)
    tgt_last_t: Dict[str, float] = {}
    tgt_dt_n = defaultdict(int); tgt_dt_m = defaultdict(float); tgt_dt_m2 = defaultdict(float)

    src_s1000 = defaultdict(float); src_c1000 = defaultdict(float)
    src_s5000 = defaultdict(float); src_c5000 = defaultdict(float)

    src_amt_m = defaultdict(float); src_amt_m2 = defaultdict(float)
    src_amt_buckets: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    src_loc_cnts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    src_type_cnts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    src_hist_ta: Dict[str, deque] = defaultdict(deque)
    src_last_small_t: Dict[str, float] = {}

    pending_labels: deque = deque()
    src_pos = defaultdict(int); src_lbl = defaultdict(int)
    tgt_pos = defaultdict(int); tgt_lbl = defaultdict(int)
    loc_pos = defaultdict(int); loc_lbl = defaultdict(int)

    # Bounded neighbor lists (cap 30) + exact degree counters
    src_tgts: Dict[str, List[str]] = defaultdict(list)
    src_tgts_set: Dict[str, set] = defaultdict(set)
    src_locs: Dict[str, List[str]] = defaultdict(list)
    tgt_srcs: Dict[str, List[str]] = defaultdict(list)
    tgt_srcs_set: Dict[str, set] = defaultdict(set)
    loc_srcs: Dict[str, List[str]] = defaultdict(list)
    src_tgt_first_t: Dict[Tuple[str, str], float] = {}

    tgt_r1: Dict[str, float] = {}
    src_r1: Dict[str, float] = {}
    loc_r1: Dict[str, float] = {}

    def _add_cap(lst: List[str], val: str, cap: int = 30) -> None:
        if val not in lst:
            if len(lst) >= cap:
                lst.pop(0)
            lst.append(val)

    def _fr(pos: int, lbl: int) -> float:
        return (pos + k_sm * prior) / (lbl + k_sm)

    two_pi = 2.0 * math.pi

    def _resolve_pending(t_cur: float) -> None:
        nonlocal prior, tot_pos, tot_lbl
        while pending_labels and pending_labels[0][0] <= t_cur:
            _, ps, pt, pl, py = pending_labels.popleft()
            tot_lbl += 1; tot_pos += py
            prior = (tot_pos + 1.5) / (tot_lbl + 10.0)
            src_lbl[ps] += 1; src_pos[ps] += py
            tgt_lbl[pt] += 1; tgt_pos[pt] += py
            loc_lbl[pl] += 1; loc_pos[pl] += py
            src_r1[ps] = _fr(src_pos[ps], src_lbl[ps])
            tgt_r1[pt] = _fr(tgt_pos[pt], tgt_lbl[pt])
            loc_r1[pl] = _fr(loc_pos[pl], loc_lbl[pl])

    i = 0
    while i < n:
        t_cur = times[i]
        j = i + 1
        while j < n and times[j] == t_cur:
            j += 1

        _resolve_pending(t_cur)

        ph1 = two_pi * (t_cur % 1000.0) / 1000.0
        ph5 = two_pi * (t_cur % 5000.0) / 5000.0
        s1, c1 = math.sin(ph1), math.cos(ph1)
        s5, c5 = math.sin(ph5), math.cos(ph5)

        for idx in range(i, j):
            s = sources[idx]; g = targets[idx]; lc = locs[idx]; tp = types[idx]; amt = amounts[idx]
            sc = src_cnt[s]

            # --- Group A ---
            if s in src_last_t:
                dt_s = max(0.0, t_cur - src_last_t[s]); ldt_s = math.log1p(dt_s)
            else:
                dt_s = 1e5; ldt_s = math.log1p(1e5)

            dn_s = src_dt_n[s]
            dm_s = src_dt_m[s] if dn_s > 0 else ldt_s
            ds_s = math.sqrt(max(0.0, src_dt_m2[s] / dn_s)) if dn_s > 1 else 0.0
            cv_s = ds_s / (dm_s + 0.1) if dn_s > 1 else 0.0
            z_s = (ldt_s - dm_s) / (ds_s + 0.25) if dn_s > 1 else 0.0
            ratio_s = math.log1p(dt_s / (math.expm1(min(dm_s, 12.0)) + 1.0)) if dn_s > 0 else 0.0

            if g in tgt_last_t:
                ldt_t = math.log1p(max(0.0, t_cur - tgt_last_t[g]))
            else:
                ldt_t = math.log1p(1e5)
            dn_t = tgt_dt_n[g]
            dm_t = tgt_dt_m[g] if dn_t > 0 else ldt_t
            ds_t = math.sqrt(max(0.0, tgt_dt_m2[g] / dn_t)) if dn_t > 1 else 0.0
            cv_t = ds_t / (dm_t + 0.1) if dn_t > 1 else 0.0
            z_t = (ldt_t - dm_t) / (ds_t + 0.25) if dn_t > 1 else 0.0

            if sc > 0:
                ms1, mc1 = src_s1000[s] / sc, src_c1000[s] / sc
                r1_c = math.hypot(ms1, mc1)
                al1 = (s1 * ms1 + c1 * mc1) / (r1_c + 1e-6) if r1_c > 1e-6 else 0.0
                brk1 = 1.0 - (s1 * ms1 + c1 * mc1)
                ms5, mc5 = src_s5000[s] / sc, src_c5000[s] / sc
                r5_c = math.hypot(ms5, mc5)
                al5 = (s5 * ms5 + c5 * mc5) / (r5_c + 1e-6) if r5_c > 1e-6 else 0.0
                brk5 = 1.0 - (s5 * ms5 + c5 * mc5)
            else:
                r1_c = al1 = brk1 = al5 = brk5 = 0.0

            if sc > 1:
                as_s = math.sqrt(max(0.0, src_amt_m2[s] / sc))
                amt_z = (amt - src_amt_m[s]) / (as_s + 1.0)
            else:
                amt_z = 0.0
            bkt = int(round(math.log1p(max(0.0, amt)) * 10.0))
            rep_rate = src_amt_buckets[s].get(bkt, 0) / sc if sc > 0 else 0.0
            loc_surp = -math.log((src_loc_cnts[s].get(lc, 0) + 0.5) / (sc + 5.0))
            type_surp = -math.log((src_type_cnts[s].get(tp, 0) + 0.5) / (sc + 5.0))

            X[idx, 0:n_a] = (
                dm_s, ds_s, cv_s, z_s, ratio_s, cv_t, z_t,
                al1, r1_c, brk1, al5, brk5, amt_z, rep_rate, loc_surp, type_surp,
            )

            # --- Group B ---
            dq = src_hist_ta[s]
            while dq and (t_cur - dq[0][0]) > 5000.0:
                dq.popleft()
            small_cnt = 0
            min_amt_win = 1e9
            small_thresh = max(20.0, 0.25 * (src_amt_m[s] if sc > 0 else 100.0))
            for pt_h, pa_h in dq:
                dt_h = t_cur - pt_h
                if 100.0 <= dt_h <= 5000.0:
                    if pa_h < min_amt_win:
                        min_amt_win = pa_h
                    if pa_h <= small_thresh:
                        small_cnt += 1
            amt_over_min = math.log1p(amt / (min_amt_win + 1.0)) if min_amt_win < 1e8 else 0.0
            dt_small = math.log1p(t_cur - src_last_small_t[s]) if s in src_last_small_t else math.log1p(1e5)
            acct_age = math.log1p(t_cur - src_first_t[s]) if s in src_first_t else 0.0
            dormancy = 1.0 if (sc >= 2 and dt_s > 5000.0) else 0.0

            s_tgts = src_tgts[s]
            if s_tgts:
                frs = [tgt_r1.get(gt, prior) for gt in s_tgts]
                max_t_fr = max(frs); mean_t_fr = sum(frs) / len(frs)
                risky_times = [t_cur - src_tgt_first_t[(s, gt)] for gt in s_tgts if tgt_pos[gt] > 0 and (s, gt) in src_tgt_first_t]
                dt_first_risky = math.log1p(max(risky_times)) if risky_times else math.log1p(1e5)
                n_risky_t = float(len(risky_times))
            else:
                max_t_fr = mean_t_fr = prior; dt_first_risky = math.log1p(1e5); n_risky_t = 0.0

            s_locs = src_locs[s]
            max_l_fr = max((loc_r1.get(ll, prior) for ll in s_locs), default=prior)

            t_srcs = tgt_srcs[g]
            if t_srcs:
                sfrs = [src_r1.get(ss, prior) for ss in t_srcs]
                max_s_fr = max(sfrs); mean_s_fr = sum(sfrs) / len(sfrs)
            else:
                max_s_fr = mean_s_fr = prior

            X[idx, n_a : n_a + n_b] = (
                math.log1p(small_cnt), amt_over_min, dt_small, acct_age, dormancy,
                max_t_fr, mean_t_fr, max_l_fr, max_s_fr, mean_s_fr,
                dt_first_risky, math.log1p(n_risky_t),
            )

            # --- Group C: 2-3 Hop Multi-Hop Graph Links ---
            if s_tgts:
                h2_vals = []; h2_degs = []; h3_vals = []
                for gt in s_tgts:
                    nbr_s = tgt_srcs[gt]
                    deg_gt = len(tgt_srcs_set[gt])
                    h2_degs.append(deg_gt)
                    if nbr_s:
                        tot_r = 0.0; cnt_r = 0
                        for ns in nbr_s:
                            if ns != s:
                                tot_r += src_r1.get(ns, prior)
                                cnt_r += 1
                        v2 = (tot_r / cnt_r) if cnt_r > 0 else prior
                        h2_vals.append(v2)
                        h3_vals.append(0.5 * tgt_r1.get(gt, prior) + 0.5 * v2)
                c_s2_mean = sum(h2_vals) / len(h2_vals) if h2_vals else prior
                c_s2_max = max(h2_vals) if h2_vals else prior
                c_s3_mean = sum(h3_vals) / len(h3_vals) if h3_vals else prior
                c_s3_max = max(h3_vals) if h3_vals else prior
                c_s2_deg_mean = math.log1p(sum(h2_degs) / len(h2_degs))
                c_s2_deg_max = math.log1p(max(h2_degs))
            else:
                c_s2_mean = c_s2_max = c_s3_mean = c_s3_max = prior
                c_s2_deg_mean = c_s2_deg_max = 0.0

            if t_srcs:
                th2_vals = []; th2_degs = []; th3_vals = []
                for ns in t_srcs:
                    nbr_t = src_tgts[ns]
                    th2_degs.append(len(src_tgts_set[ns]))
                    if nbr_t:
                        v2t = sum(tgt_r1.get(nt, prior) for nt in nbr_t) / len(nbr_t)
                        th2_vals.append(v2t)
                        th3_vals.append(0.5 * src_r1.get(ns, prior) + 0.5 * v2t)
                c_t2_mean = sum(th2_vals) / len(th2_vals) if th2_vals else prior
                c_t2_max = max(th2_vals) if th2_vals else prior
                c_t3_mean = sum(th3_vals) / len(th3_vals) if th3_vals else prior
                c_t2_deg_mean = math.log1p(sum(th2_degs) / len(th2_degs))
            else:
                c_t2_mean = c_t2_max = c_t3_mean = prior
                c_t2_deg_mean = 0.0

            l_srcs = loc_srcs[lc]
            c_cur_loc_2hop = (sum(src_r1.get(ns, prior) for ns in l_srcs) / len(l_srcs)) if l_srcs else prior

            X[idx, n_a + n_b :] = (
                c_s2_mean, c_s2_max, c_t2_mean, c_t2_max,
                c_s3_mean, c_s3_max, c_t3_mean,
                c_s2_deg_mean, c_s2_deg_max, c_t2_deg_mean,
                mean_s_fr, c_cur_loc_2hop,
            )

        # 2. Update state strictly AFTER reading features
        for idx in range(i, j):
            s = sources[idx]; g = targets[idx]; lc = locs[idx]; tp = types[idx]; amt = amounts[idx]

            if s in src_last_t:
                ldt_s = math.log1p(max(0.0, t_cur - src_last_t[s]))
                src_dt_n[s] += 1
                delta = ldt_s - src_dt_m[s]
                src_dt_m[s] += delta / src_dt_n[s]
                src_dt_m2[s] += delta * (ldt_s - src_dt_m[s])
            else:
                src_first_t[s] = t_cur
            src_last_t[s] = t_cur

            if g in tgt_last_t:
                ldt_t = math.log1p(max(0.0, t_cur - tgt_last_t[g]))
                tgt_dt_n[g] += 1
                delta = ldt_t - tgt_dt_m[g]
                tgt_dt_m[g] += delta / tgt_dt_n[g]
                tgt_dt_m2[g] += delta * (ldt_t - tgt_dt_m[g])
            tgt_last_t[g] = t_cur

            src_cnt[s] += 1; tgt_cnt[g] += 1
            delta_a = amt - src_amt_m[s]
            src_amt_m[s] += delta_a / src_cnt[s]
            src_amt_m2[s] += delta_a * (amt - src_amt_m[s])

            src_s1000[s] += s1; src_c1000[s] += c1
            src_s5000[s] += s5; src_c5000[s] += c5

            bkt = int(round(math.log1p(max(0.0, amt)) * 10.0))
            src_amt_buckets[s][bkt] += 1
            src_loc_cnts[s][lc] += 1
            src_type_cnts[s][tp] += 1

            src_hist_ta[s].append((t_cur, amt))
            if amt <= max(20.0, 0.25 * src_amt_m[s]):
                src_last_small_t[s] = t_cur

            _add_cap(src_tgts[s], g, 30); src_tgts_set[s].add(g)
            _add_cap(src_locs[s], lc, 30)
            _add_cap(tgt_srcs[g], s, 30); tgt_srcs_set[g].add(s)
            _add_cap(loc_srcs[lc], s, 30)
            if (s, g) not in src_tgt_first_t:
                src_tgt_first_t[(s, g)] = t_cur

            if idx < train_end and labels[idx] < 2:
                pending_labels.append((t_cur + label_delay, s, g, lc, int(labels[idx])))

        i = j

    return X, names, groups, is_pure


def verify_sffsd_causality(
    df: pd.DataFrame,
    X_orig: np.ndarray,
    train_end: int = 46728,
    label_delay: float = 1000.0,
    probe_idx: int = 62304,
) -> Dict[str, Any]:
    rng = np.random.default_rng(98765)
    n = len(df)

    df1 = df.copy()
    df1.loc[probe_idx + 1 :, "Amount"] = rng.uniform(0, 5000, size=n - probe_idx - 1)
    df1.loc[probe_idx + 1 :, "Labels"] = rng.integers(0, 3, size=n - probe_idx - 1)
    X1, _, _, _ = compute_sffsd_longrange_features(df1, train_end=train_end, label_delay=label_delay)
    d_future = float(np.max(np.abs(X1[: probe_idx + 1] - X_orig[: probe_idx + 1])))

    probe_tr = 40000
    t_probe = float(df["Time"].iloc[probe_tr])
    df2 = df.copy()
    in_delay = df2["Time"] > (t_probe - label_delay)
    df2.loc[in_delay, "Labels"] = 1 - df2.loc[in_delay, "Labels"].clip(0, 1)
    X2, _, _, _ = compute_sffsd_longrange_features(df2, train_end=train_end, label_delay=label_delay)
    d_delay = float(np.max(np.abs(X2[probe_tr] - X_orig[probe_tr])))

    return {
        "gate1f_pass": bool(d_future == 0.0 and d_delay == 0.0),
        "max_delta_future_perturbation": d_future,
        "max_delta_label_delay_perturbation": d_delay,
        "probe_test_idx": probe_idx,
        "probe_train_delay_idx": probe_tr,
        "label_delay_steps": label_delay,
    }
