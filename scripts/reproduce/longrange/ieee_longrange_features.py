#!/usr/bin/env python3
"""RG-82: Strictly past-only Long-Range Dependency Features (T-GRAB A/B/C) for IEEE-CIS.

Strict 30-day label delay (2,592,000 seconds) and strictly causal running prior.
Uses integer-encoded entities and bounded neighbor sets so 590,540 rows run in ~20-35s.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple

import numpy as np

DAY = 86400.0
DELAY_30D = 30.0 * DAY
MISSING_TOKENS = {"", "nan", "none", "null", "missing", "unknown", "-1"}


def encode_entity(arr: np.ndarray) -> Tuple[np.ndarray, int]:
    """Map string array to compact int32 IDs (0..M-1), with -1 for missing/empty values."""
    mapping: Dict[str, int] = {}
    out = np.full(len(arr), -1, dtype=np.int32)
    nxt = 0
    for i, raw in enumerate(arr):
        s = str(raw).strip()
        if not s or s.lower() in MISSING_TOKENS:
            continue
        eid = mapping.get(s)
        if eid is None:
            eid = nxt
            mapping[s] = eid
            nxt += 1
        out[i] = eid
    return out, nxt


def compute_ieee_longrange_features(
    times: np.ndarray,
    amt: np.ndarray,
    y: np.ndarray,
    entities: Dict[str, np.ndarray],
    label_delay: float = DELAY_30D,
) -> Tuple[np.ndarray, List[str], Dict[str, List[int]]]:
    """Single chronological pass extracting Groups A (18), B (14), C (12) = 44 features."""
    n = len(times)
    assert np.all(np.diff(times) >= 0), "IEEE-CIS must be chronologically sorted"

    uid_id, n_uid = encode_entity(entities["uid"])
    c1_id, n_c1 = encode_entity(entities["card1"])
    dev_id, n_dev = encode_entity(entities["device"])
    em_id, n_em = encode_entity(entities["p_email"])
    ad_id, n_ad = encode_entity(entities["address"])

    group_a_names = [
        "A_uid_hour_align", "A_uid_hour_conc", "A_uid_hour_break", "A_uid_hour_surprise",
        "A_uid_dow_align", "A_uid_dow_break", "A_uid_dow_surprise",
        "A_uid_dom_align", "A_uid_dom_break",
        "A_uid_dt_cv", "A_uid_dt_z", "A_uid_dt_exp_actual_ratio",
        "A_uid_amt_repeat_rate",
        "A_card1_hour_break", "A_card1_hour_surprise",
        "A_card1_dow_break", "A_card1_dt_cv", "A_card1_dt_z",
    ]
    group_b_names = [
        "B_uid_small_probe_cnt_1_14d", "B_uid_small_probe_cnt_14_60d",
        "B_uid_amt_over_min_1_14d", "B_uid_dt_since_small_probe_log",
        "B_uid_acct_age_days_log", "B_uid_dormancy_wakeup", "B_uid_amt_over_first_log",
        "B_uid_past_dev_max_fr_30d", "B_uid_past_email_max_fr_30d", "B_uid_past_addr_max_fr_30d",
        "B_card1_past_dev_max_fr_30d",
        "B_uid_dt_first_risky_ent_days_log", "B_uid_n_risky_ents_30d_log",
        "B_card1_small_probe_cnt_1_14d",
    ]
    group_c_names = [
        "C_cur_dev_2hop_uid_fr_mean", "C_cur_dev_2hop_uid_fr_max",
        "C_cur_email_2hop_uid_fr_mean", "C_cur_addr_2hop_uid_fr_mean",
        "C_uid_2hop_via_dev_fr_max", "C_uid_2hop_via_email_fr_max", "C_uid_2hop_via_addr_fr_max",
        "C_uid_3hop_risk_mean", "C_uid_3hop_risk_max",
        "C_cur_dev_2hop_deg_log", "C_cur_addr_2hop_deg_log", "C_uid_2hop_tot_reach_log",
    ]
    names = group_a_names + group_b_names + group_c_names
    n_a, n_b, n_c = len(group_a_names), len(group_b_names), len(group_c_names)
    groups = {
        "A_periodicity": list(range(0, n_a)),
        "B_delayed_cause": list(range(n_a, n_a + n_b)),
        "C_multihop_graph": list(range(n_a + n_b, n_a + n_b + n_c)),
    }

    X = np.zeros((n, len(names)), dtype=np.float32)

    # Strictly causal running prior (starts at 0.035, updated ONLY as 30d-delayed labels resolve)
    prior = 0.035
    tot_pos = 0
    tot_lbl = 0
    k_sm = 20.0

    # --- Compact numpy state arrays for Group A (uid & card1) ---
    u_cnt = np.zeros(n_uid, dtype=np.int32)
    u_last_t = np.full(n_uid, -1.0, dtype=np.float64)
    u_first_t = np.full(n_uid, -1.0, dtype=np.float64)
    u_first_amt = np.zeros(n_uid, dtype=np.float64)
    u_amt_sum = np.zeros(n_uid, dtype=np.float64)
    u_dt_n = np.zeros(n_uid, dtype=np.int32)
    u_dt_m = np.zeros(n_uid, dtype=np.float64)
    u_dt_m2 = np.zeros(n_uid, dtype=np.float64)
    u_sh = np.zeros(n_uid, dtype=np.float64); u_ch = np.zeros(n_uid, dtype=np.float64)
    u_sd = np.zeros(n_uid, dtype=np.float64); u_cd = np.zeros(n_uid, dtype=np.float64)
    u_sm = np.zeros(n_uid, dtype=np.float64); u_cm = np.zeros(n_uid, dtype=np.float64)
    u_h_hist = np.zeros((n_uid, 24), dtype=np.int32)
    u_d_hist = np.zeros((n_uid, 7), dtype=np.int32)
    u_amt_bkts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))

    c_cnt = np.zeros(n_c1, dtype=np.int32)
    c_last_t = np.full(n_c1, -1.0, dtype=np.float64)
    c_amt_sum = np.zeros(n_c1, dtype=np.float64)
    c_dt_n = np.zeros(n_c1, dtype=np.int32)
    c_dt_m = np.zeros(n_c1, dtype=np.float64)
    c_dt_m2 = np.zeros(n_c1, dtype=np.float64)
    c_sh = np.zeros(n_c1, dtype=np.float64); c_ch = np.zeros(n_c1, dtype=np.float64)
    c_sd = np.zeros(n_c1, dtype=np.float64); c_cd = np.zeros(n_c1, dtype=np.float64)
    c_h_hist = np.zeros((n_c1, 24), dtype=np.int32)

    # --- Group B state ---
    u_ta_hist: Dict[int, deque] = defaultdict(deque)  # (t, amt) up to 60 days
    c_ta_hist: Dict[int, deque] = defaultdict(deque)  # (t, amt) up to 14 days
    u_last_small_t = np.full(n_uid, -1.0, dtype=np.float64)

    # Delayed 30d label queue: (resolve_time, uid, card1, dev, em, ad, y_val)
    pending: deque = deque()
    u_pos = np.zeros(n_uid, dtype=np.int32); u_lbl = np.zeros(n_uid, dtype=np.int32)
    dev_pos = np.zeros(n_dev, dtype=np.int32); dev_lbl = np.zeros(n_dev, dtype=np.int32)
    em_pos = np.zeros(n_em, dtype=np.int32); em_lbl = np.zeros(n_em, dtype=np.int32)
    ad_pos = np.zeros(n_ad, dtype=np.int32); ad_lbl = np.zeros(n_ad, dtype=np.int32)

    # Bounded past entity sets (cap at 16 most recent distinct entities per uid/entity for O(1) speed)
    u_devs: Dict[int, List[int]] = defaultdict(list)
    u_ems: Dict[int, List[int]] = defaultdict(list)
    u_ads: Dict[int, List[int]] = defaultdict(list)
    c_devs: Dict[int, List[int]] = defaultdict(list)
    u_ent_first_t: Dict[Tuple[int, int, int], float] = {}  # (uid, kind, eid) -> first_t

    # Reverse bounded neighbor lists: entity -> up to 24 distinct uids
    dev_uids: Dict[int, List[int]] = defaultdict(list)
    em_uids: Dict[int, List[int]] = defaultdict(list)
    ad_uids: Dict[int, List[int]] = defaultdict(list)
    dev_deg = np.zeros(n_dev, dtype=np.int32)
    ad_deg = np.zeros(n_ad, dtype=np.int32)

    def _add_bounded(lst: List[int], val: int, cap: int = 16) -> bool:
        if val in lst:
            return False
        if len(lst) >= cap:
            lst.pop(0)
        lst.append(val)
        return True

    def _fr(pos: int, lbl: int, pr: float) -> float:
        return (pos + k_sm * pr) / (lbl + k_sm)

    two_pi = 2.0 * math.pi
    inv_day = 1.0 / DAY
    inv_week = 1.0 / (7.0 * DAY)
    inv_month = 1.0 / (30.0 * DAY)

    i = 0
    while i < n:
        t_cur = times[i]
        j = i + 1
        while j < n and times[j] == t_cur:
            j += 1

        # 0. Resolve any delayed labels with resolve_time <= t_cur
        while pending and pending[0][0] <= t_cur:
            _, pu, pc, pd_, pe, pa, py = pending.popleft()
            tot_lbl += 1
            tot_pos += py
            prior = (tot_pos + 0.7) / (tot_lbl + 20.0)
            if pu >= 0:
                u_lbl[pu] += 1; u_pos[pu] += py
            if pd_ >= 0:
                dev_lbl[pd_] += 1; dev_pos[pd_] += py
            if pe >= 0:
                em_lbl[pe] += 1; em_pos[pe] += py
            if pa >= 0:
                ad_lbl[pa] += 1; ad_pos[pa] += py

        # Precompute time-of-day/week/month phases for this timestamp
        h_frac = (t_cur % DAY) * inv_day
        h_bin = int(h_frac * 24.0) % 24
        sh_now, ch_now = math.sin(two_pi * h_frac), math.cos(two_pi * h_frac)

        d_frac = (t_cur % (7.0 * DAY)) * inv_week
        d_bin = int(d_frac * 7.0) % 7
        sd_now, cd_now = math.sin(two_pi * d_frac), math.cos(two_pi * d_frac)

        m_frac = (t_cur % (30.0 * DAY)) * inv_month
        sm_now, cm_now = math.sin(two_pi * m_frac), math.cos(two_pi * m_frac)

        # 1. Read features strictly from past state
        for idx in range(i, j):
            u = int(uid_id[idx])
            c = int(c1_id[idx])
            d = int(dev_id[idx])
            e = int(em_id[idx])
            a = int(ad_id[idx])
            val_amt = float(amt[idx])

            # --- Group A ---
            if u >= 0 and u_cnt[u] > 0:
                uc = int(u_cnt[u])
                msh, mch = u_sh[u] / uc, u_ch[u] / uc
                rh = math.hypot(msh, mch)
                u_h_al = (sh_now * msh + ch_now * mch) / (rh + 1e-6) if rh > 1e-6 else 0.0
                u_h_brk = 1.0 - (sh_now * msh + ch_now * mch)
                u_h_surp = -math.log((u_h_hist[u, h_bin] + 0.5) / (uc + 12.0))

                msd, mcd = u_sd[u] / uc, u_cd[u] / uc
                rd = math.hypot(msd, mcd)
                u_d_al = (sd_now * msd + cd_now * mcd) / (rd + 1e-6) if rd > 1e-6 else 0.0
                u_d_brk = 1.0 - (sd_now * msd + cd_now * mcd)
                u_d_surp = -math.log((u_d_hist[u, d_bin] + 0.5) / (uc + 3.5))

                msm, mcm = u_sm[u] / uc, u_cm[u] / uc
                rm = math.hypot(msm, mcm)
                u_m_al = (sm_now * msm + cm_now * mcm) / (rm + 1e-6) if rm > 1e-6 else 0.0
                u_m_brk = 1.0 - (sm_now * msm + cm_now * mcm)

                dt_u = max(0.0, t_cur - u_last_t[u])
                ldt_u = math.log1p(dt_u)
                udn = int(u_dt_n[u])
                if udn > 1:
                    udm = u_dt_m[u]
                    uds = math.sqrt(max(0.0, u_dt_m2[u] / udn))
                    u_dt_cv = uds / (udm + 0.1)
                    u_dt_z = (ldt_u - udm) / (uds + 0.25)
                    u_dt_rat = math.log1p(dt_u / (math.expm1(min(udm, 18.0)) + 1.0))
                elif udn == 1:
                    udm = u_dt_m[u]
                    u_dt_cv = 0.0; u_dt_z = 0.0
                    u_dt_rat = math.log1p(dt_u / (math.expm1(min(udm, 18.0)) + 1.0))
                else:
                    u_dt_cv = 0.0; u_dt_z = 0.0; u_dt_rat = 0.0

                bkt = int(round(math.log1p(max(0.0, val_amt)) * 20.0))
                u_rep = u_amt_bkts[u].get(bkt, 0) / uc
            else:
                u_h_al = rh = u_h_brk = u_d_al = u_d_brk = u_m_al = u_m_brk = 0.0
                u_h_surp = math.log(24.0); u_d_surp = math.log(7.0)
                u_dt_cv = u_dt_z = u_dt_rat = u_rep = 0.0
                dt_u = 1e9

            if c >= 0 and c_cnt[c] > 0:
                cc = int(c_cnt[c])
                c_h_brk = 1.0 - (sh_now * (c_sh[c] / cc) + ch_now * (c_ch[c] / cc))
                c_h_surp = -math.log((c_h_hist[c, h_bin] + 0.5) / (cc + 12.0))
                c_d_brk = 1.0 - (sd_now * (c_sd[c] / cc) + cd_now * (c_cd[c] / cc))
                dt_c = max(0.0, t_cur - c_last_t[c])
                ldt_c = math.log1p(dt_c)
                cdn = int(c_dt_n[c])
                if cdn > 1:
                    cdm = c_dt_m[c]
                    cds = math.sqrt(max(0.0, c_dt_m2[c] / cdn))
                    c_dt_cv = cds / (cdm + 0.1)
                    c_dt_z = (ldt_c - cdm) / (cds + 0.25)
                else:
                    c_dt_cv = 0.0; c_dt_z = 0.0
            else:
                c_h_brk = c_d_brk = c_dt_cv = c_dt_z = 0.0
                c_h_surp = math.log(24.0)

            X[idx, 0:n_a] = (
                u_h_al, rh, u_h_brk, u_h_surp,
                u_d_al, u_d_brk, u_d_surp,
                u_m_al, u_m_brk,
                u_dt_cv, u_dt_z, u_dt_rat, u_rep,
                c_h_brk, c_h_surp, c_d_brk, c_dt_cv, c_dt_z,
            )

            # --- Group B: Delayed Cause-and-Effect ---
            sp_1_14 = 0
            sp_14_60 = 0
            min_1_14 = 1e9
            if u >= 0 and u_cnt[u] > 0:
                dq = u_ta_hist[u]
                while dq and (t_cur - dq[0][0]) > 60.0 * DAY:
                    dq.popleft()
                u_mean_amt = u_amt_sum[u] / u_cnt[u]
                sth = max(10.0, 0.25 * u_mean_amt)
                for pt_h, pa_h in dq:
                    dt_h = t_cur - pt_h
                    if DAY <= dt_h <= 14.0 * DAY:
                        if pa_h < min_1_14:
                            min_1_14 = pa_h
                        if pa_h <= sth:
                            sp_1_14 += 1
                    elif 14.0 * DAY < dt_h <= 60.0 * DAY:
                        if pa_h <= sth:
                            sp_14_60 += 1
                b_amt_over_min = math.log1p(val_amt / (min_1_14 + 1.0)) if min_1_14 < 1e8 else 0.0
                b_dt_small = math.log1p((t_cur - u_last_small_t[u]) * inv_day) if u_last_small_t[u] >= 0.0 else math.log1p(200.0)
                b_age = math.log1p((t_cur - u_first_t[u]) * inv_day)
                b_dorm = 1.0 if (u_cnt[u] >= 2 and dt_u > 14.0 * DAY) else 0.0
                b_over_first = math.log1p(val_amt / (u_first_amt[u] + 1.0))
            else:
                b_amt_over_min = 0.0
                b_dt_small = math.log1p(200.0)
                b_age = 0.0; b_dorm = 0.0; b_over_first = 0.0

            c_sp_1_14 = 0
            if c >= 0 and c_cnt[c] > 0:
                dqc = c_ta_hist[c]
                while dqc and (t_cur - dqc[0][0]) > 14.0 * DAY:
                    dqc.popleft()
                c_sth = max(10.0, 0.25 * (c_amt_sum[c] / c_cnt[c]))
                for pt_h, pa_h in dqc:
                    if DAY <= (t_cur - pt_h) <= 14.0 * DAY and pa_h <= c_sth:
                        c_sp_1_14 += 1

            # Delayed 30d risky entity contact for uid & card1
            b_u_dev_max = prior
            b_u_em_max = prior
            b_u_ad_max = prior
            b_c_dev_max = prior
            risky_dts = []
            n_risky = 0
            if u >= 0:
                for pd_ in u_devs[u]:
                    fr = _fr(int(dev_pos[pd_]), int(dev_lbl[pd_]), prior)
                    if fr > b_u_dev_max:
                        b_u_dev_max = fr
                    if dev_pos[pd_] > 0:
                        n_risky += 1
                        ft = u_ent_first_t.get((u, 0, pd_), t_cur)
                        risky_dts.append((t_cur - ft) * inv_day)
                for pe in u_ems[u]:
                    fr = _fr(int(em_pos[pe]), int(em_lbl[pe]), prior)
                    if fr > b_u_em_max:
                        b_u_em_max = fr
                    if em_pos[pe] > 0:
                        n_risky += 1
                        ft = u_ent_first_t.get((u, 1, pe), t_cur)
                        risky_dts.append((t_cur - ft) * inv_day)
                for pa in u_ads[u]:
                    fr = _fr(int(ad_pos[pa]), int(ad_lbl[pa]), prior)
                    if fr > b_u_ad_max:
                        b_u_ad_max = fr
                    if ad_pos[pa] > 0:
                        n_risky += 1
                        ft = u_ent_first_t.get((u, 2, pa), t_cur)
                        risky_dts.append((t_cur - ft) * inv_day)
            if c >= 0:
                for pd_ in c_devs[c]:
                    fr = _fr(int(dev_pos[pd_]), int(dev_lbl[pd_]), prior)
                    if fr > b_c_dev_max:
                        b_c_dev_max = fr

            b_dt_first_risky = math.log1p(max(risky_dts)) if risky_dts else math.log1p(200.0)

            X[idx, n_a : n_a + n_b] = (
                math.log1p(sp_1_14), math.log1p(sp_14_60),
                b_amt_over_min, b_dt_small,
                b_age, b_dorm, b_over_first,
                b_u_dev_max, b_u_em_max, b_u_ad_max, b_c_dev_max,
                b_dt_first_risky, math.log1p(n_risky), math.log1p(c_sp_1_14),
            )

            # --- Group C: 2-3 Hop Multi-Hop Graph Links ---
            def _ent_2hop(ulst: List[int], self_u: int) -> Tuple[float, float]:
                if not ulst:
                    return prior, prior
                s_fr = 0.0; m_fr = 0.0; cnt_o = 0
                for ou in ulst:
                    if ou == self_u:
                        continue
                    fr = _fr(int(u_pos[ou]), int(u_lbl[ou]), prior)
                    s_fr += fr
                    if fr > m_fr:
                        m_fr = fr
                    cnt_o += 1
                if cnt_o == 0:
                    return prior, prior
                return s_fr / cnt_o, m_fr

            c_dev_m, c_dev_x = _ent_2hop(dev_uids[d], u) if d >= 0 else (prior, prior)
            c_em_m, _ = _ent_2hop(em_uids[e], u) if e >= 0 else (prior, prior)
            c_ad_m, _ = _ent_2hop(ad_uids[a], u) if a >= 0 else (prior, prior)

            c_u2_dev = prior
            c_u2_em = prior
            c_u2_ad = prior
            h3_vals = []
            tot_reach = 0
            if u >= 0:
                for pd_ in u_devs[u]:
                    m2, x2 = _ent_2hop(dev_uids[pd_], u)
                    if x2 > c_u2_dev:
                        c_u2_dev = x2
                    tot_reach += int(dev_deg[pd_])
                    h3_vals.append(0.5 * _fr(int(dev_pos[pd_]), int(dev_lbl[pd_]), prior) + 0.5 * m2)
                for pe in u_ems[u]:
                    m2, x2 = _ent_2hop(em_uids[pe], u)
                    if x2 > c_u2_em:
                        c_u2_em = x2
                    h3_vals.append(0.5 * _fr(int(em_pos[pe]), int(em_lbl[pe]), prior) + 0.5 * m2)
                for pa in u_ads[u]:
                    m2, x2 = _ent_2hop(ad_uids[pa], u)
                    if x2 > c_u2_ad:
                        c_u2_ad = x2
                    tot_reach += int(ad_deg[pa])
                    h3_vals.append(0.5 * _fr(int(ad_pos[pa]), int(ad_lbl[pa]), prior) + 0.5 * m2)

            c_h3_m = sum(h3_vals) / len(h3_vals) if h3_vals else prior
            c_h3_x = max(h3_vals) if h3_vals else prior
            c_dev_deg = math.log1p(int(dev_deg[d])) if d >= 0 else 0.0
            c_ad_deg = math.log1p(int(ad_deg[a])) if a >= 0 else 0.0

            X[idx, n_a + n_b :] = (
                c_dev_m, c_dev_x, c_em_m, c_ad_m,
                c_u2_dev, c_u2_em, c_u2_ad,
                c_h3_m, c_h3_x,
                c_dev_deg, c_ad_deg, math.log1p(tot_reach),
            )

        # 2. Update state strictly AFTER reading features
        for idx in range(i, j):
            u = int(uid_id[idx])
            c = int(c1_id[idx])
            d = int(dev_id[idx])
            e = int(em_id[idx])
            a = int(ad_id[idx])
            val_amt = float(amt[idx])

            if u >= 0:
                if u_last_t[u] >= 0.0:
                    ldt_u = math.log1p(max(0.0, t_cur - u_last_t[u]))
                    u_dt_n[u] += 1
                    dn = int(u_dt_n[u])
                    dl = ldt_u - u_dt_m[u]
                    u_dt_m[u] += dl / dn
                    u_dt_m2[u] += dl * (ldt_u - u_dt_m[u])
                else:
                    u_first_t[u] = t_cur
                    u_first_amt[u] = val_amt
                u_last_t[u] = t_cur
                u_cnt[u] += 1
                u_amt_sum[u] += val_amt
                u_sh[u] += sh_now; u_ch[u] += ch_now
                u_sd[u] += sd_now; u_cd[u] += cd_now
                u_sm[u] += sm_now; u_cm[u] += cm_now
                u_h_hist[u, h_bin] += 1
                u_d_hist[u, d_bin] += 1
                bkt = int(round(math.log1p(max(0.0, val_amt)) * 20.0))
                u_amt_bkts[u][bkt] += 1
                u_ta_hist[u].append((t_cur, val_amt))
                if val_amt <= max(10.0, 0.25 * (u_amt_sum[u] / u_cnt[u])):
                    u_last_small_t[u] = t_cur
                if d >= 0:
                    _add_bounded(u_devs[u], d, 16)
                    if (u, 0, d) not in u_ent_first_t:
                        u_ent_first_t[(u, 0, d)] = t_cur
                    if _add_bounded(dev_uids[d], u, 24):
                        dev_deg[d] += 1
                if e >= 0:
                    _add_bounded(u_ems[u], e, 16)
                    if (u, 1, e) not in u_ent_first_t:
                        u_ent_first_t[(u, 1, e)] = t_cur
                    _add_bounded(em_uids[e], u, 24)
                if a >= 0:
                    _add_bounded(u_ads[u], a, 16)
                    if (u, 2, a) not in u_ent_first_t:
                        u_ent_first_t[(u, 2, a)] = t_cur
                    if _add_bounded(ad_uids[a], u, 24):
                        ad_deg[a] += 1

            if c >= 0:
                if c_last_t[c] >= 0.0:
                    ldt_c = math.log1p(max(0.0, t_cur - c_last_t[c]))
                    c_dt_n[c] += 1
                    dn = int(c_dt_n[c])
                    dl = ldt_c - c_dt_m[c]
                    c_dt_m[c] += dl / dn
                    c_dt_m2[c] += dl * (ldt_c - c_dt_m[c])
                c_last_t[c] = t_cur
                c_cnt[c] += 1
                c_amt_sum[c] += val_amt
                c_sh[c] += sh_now; c_ch[c] += ch_now
                c_sd[c] += sd_now; c_cd[c] += cd_now
                c_h_hist[c, h_bin] += 1
                c_ta_hist[c].append((t_cur, val_amt))
                if d >= 0:
                    _add_bounded(c_devs[c], d, 16)

            pending.append((t_cur + label_delay, u, c, d, e, a, int(y[idx])))

        i = j

    return X, names, groups


def verify_ieee_causality(
    times: np.ndarray,
    amt: np.ndarray,
    y: np.ndarray,
    entities: Dict[str, np.ndarray],
    X_orig: np.ndarray,
    probe_idx: int = 501959,
    label_delay: float = DELAY_30D,
) -> Dict[str, Any]:
    """Leak Gate 1F on IEEE-CIS:
    1. Perturb all rows strictly after probe_idx -> X[:probe_idx+1] must have 0.0 delta.
    2. Perturb all labels y with times > times[probe_idx] - 30d -> X[probe_idx] must have 0.0 delta.
    """
    rng = np.random.default_rng(54321)
    n = len(times)

    # Check 1: future rows strictly > probe_idx
    amt1 = amt.copy(); amt1[probe_idx + 1 :] = rng.uniform(1, 5000, size=n - probe_idx - 1)
    y1 = y.copy(); y1[probe_idx + 1 :] = rng.integers(0, 2, size=n - probe_idx - 1)
    X1, _, _ = compute_ieee_longrange_features(times, amt1, y1, entities, label_delay=label_delay)
    d_future = float(np.max(np.abs(X1[: probe_idx + 1] - X_orig[: probe_idx + 1])))

    # Check 2: 30-day label delay perturbation
    t_probe = float(times[probe_idx])
    y2 = y.copy()
    in_delay = times > (t_probe - label_delay)
    y2[in_delay] = 1 - y2[in_delay]
    X2, _, _ = compute_ieee_longrange_features(times, amt, y2, entities, label_delay=label_delay)
    d_delay = float(np.max(np.abs(X2[probe_idx] - X_orig[probe_idx])))

    return {
        "gate1f_pass": bool(d_future == 0.0 and d_delay == 0.0),
        "max_delta_future_perturbation": d_future,
        "max_delta_label_delay_30d_perturbation": d_delay,
        "probe_idx": probe_idx,
        "label_delay_days": label_delay / DAY,
    }
