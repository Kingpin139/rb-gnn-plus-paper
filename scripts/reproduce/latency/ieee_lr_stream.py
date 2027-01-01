"""Streaming IEEE-CIS long-range (T-GRAB A/B/C) features, auto-generated from
rg82-longrange/ieee_longrange_features.py. Verified identical in verify_ieee_stream.py.

Tie handling: rows sharing a timestamp do not see each other. Call begin(idx) for the first row of a
timestamp group, featurize() each row of the group, then update() each row of the group."""
import math
from collections import defaultdict, deque
from typing import Any, Dict, List, Tuple
import numpy as np
from ieee_longrange_features import encode_entity, DAY, DELAY_30D


class IEEELongRangeStream:
    def __init__(self, times, amt, y, entities, label_delay=DELAY_30D):
        self.times = np.asarray(times, dtype=np.float64)
        self.amt = amt
        self.y = y
        self.label_delay = label_delay
        uid_id, n_uid = encode_entity(entities["uid"])
        c1_id, n_c1 = encode_entity(entities["card1"])
        dev_id, n_dev = encode_entity(entities["device"])
        em_id, n_em = encode_entity(entities["p_email"])
        ad_id, n_ad = encode_entity(entities["address"])
        self.uid_id, self.c1_id, self.dev_id, self.em_id, self.ad_id = uid_id, c1_id, dev_id, em_id, ad_id
        self.n_feat = 44
        self.n_a = 18
        self.n_b = 14

        # Strictly causal running self.prior (starts at 0.035, updated ONLY as 30d-delayed labels resolve)
        self.prior = 0.035
        self.tot_pos = 0
        self.tot_lbl = 0
        self.k_sm = 20.0

        # --- Compact numpy state arrays for Group A (uid & card1) ---
        self.u_cnt = np.zeros(n_uid, dtype=np.int32)
        self.u_last_t = np.full(n_uid, -1.0, dtype=np.float64)
        self.u_first_t = np.full(n_uid, -1.0, dtype=np.float64)
        self.u_first_amt = np.zeros(n_uid, dtype=np.float64)
        self.u_amt_sum = np.zeros(n_uid, dtype=np.float64)
        self.u_dt_n = np.zeros(n_uid, dtype=np.int32)
        self.u_dt_m = np.zeros(n_uid, dtype=np.float64)
        self.u_dt_m2 = np.zeros(n_uid, dtype=np.float64)
        self.u_sh = np.zeros(n_uid, dtype=np.float64); self.u_ch = np.zeros(n_uid, dtype=np.float64)
        self.u_sd = np.zeros(n_uid, dtype=np.float64); self.u_cd = np.zeros(n_uid, dtype=np.float64)
        self.u_sm = np.zeros(n_uid, dtype=np.float64); self.u_cm = np.zeros(n_uid, dtype=np.float64)
        self.u_h_hist = np.zeros((n_uid, 24), dtype=np.int32)
        self.u_d_hist = np.zeros((n_uid, 7), dtype=np.int32)
        self.u_amt_bkts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))

        self.c_cnt = np.zeros(n_c1, dtype=np.int32)
        self.c_last_t = np.full(n_c1, -1.0, dtype=np.float64)
        self.c_amt_sum = np.zeros(n_c1, dtype=np.float64)
        self.c_dt_n = np.zeros(n_c1, dtype=np.int32)
        self.c_dt_m = np.zeros(n_c1, dtype=np.float64)
        self.c_dt_m2 = np.zeros(n_c1, dtype=np.float64)
        self.c_sh = np.zeros(n_c1, dtype=np.float64); self.c_ch = np.zeros(n_c1, dtype=np.float64)
        self.c_sd = np.zeros(n_c1, dtype=np.float64); self.c_cd = np.zeros(n_c1, dtype=np.float64)
        self.c_h_hist = np.zeros((n_c1, 24), dtype=np.int32)

        # --- Group B state ---
        self.u_ta_hist: Dict[int, deque] = defaultdict(deque)  # (t, self.amt) up to 60 days
        self.c_ta_hist: Dict[int, deque] = defaultdict(deque)  # (t, self.amt) up to 14 days
        self.u_last_small_t = np.full(n_uid, -1.0, dtype=np.float64)

        # Delayed 30d label queue: (resolve_time, uid, card1, dev, em, ad, y_val)
        self.pending: deque = deque()
        self.u_pos = np.zeros(n_uid, dtype=np.int32); self.u_lbl = np.zeros(n_uid, dtype=np.int32)
        self.dev_pos = np.zeros(n_dev, dtype=np.int32); self.dev_lbl = np.zeros(n_dev, dtype=np.int32)
        self.em_pos = np.zeros(n_em, dtype=np.int32); self.em_lbl = np.zeros(n_em, dtype=np.int32)
        self.ad_pos = np.zeros(n_ad, dtype=np.int32); self.ad_lbl = np.zeros(n_ad, dtype=np.int32)

        # Bounded past entity sets (cap at 16 most recent distinct entities per uid/entity for O(1) speed)
        self.u_devs: Dict[int, List[int]] = defaultdict(list)
        self.u_ems: Dict[int, List[int]] = defaultdict(list)
        self.u_ads: Dict[int, List[int]] = defaultdict(list)
        self.c_devs: Dict[int, List[int]] = defaultdict(list)
        self.u_ent_first_t: Dict[Tuple[int, int, int], float] = {}  # (uid, kind, eid) -> first_t

        # Reverse bounded neighbor lists: entity -> up to 24 distinct uids
        self.dev_uids: Dict[int, List[int]] = defaultdict(list)
        self.em_uids: Dict[int, List[int]] = defaultdict(list)
        self.ad_uids: Dict[int, List[int]] = defaultdict(list)
        self.dev_deg = np.zeros(n_dev, dtype=np.int32)
        self.ad_deg = np.zeros(n_ad, dtype=np.int32)

        self.two_pi = 2.0 * math.pi
        self.inv_day = 1.0 / DAY
        self.inv_week = 1.0 / (7.0 * DAY)
        self.inv_month = 1.0 / (30.0 * DAY)


    @staticmethod
    def _add_bounded(lst, val, cap=16):
        if val in lst:
            return False
        if len(lst) >= cap:
            lst.pop(0)
        lst.append(val)
        return True

    def _fr(self, pos, lbl, pr):
        return (pos + self.k_sm * pr) / (lbl + self.k_sm)

    def begin(self, idx):
        t_cur = self.times[idx]

        # 0. Resolve any delayed labels with resolve_time <= t_cur
        while self.pending and self.pending[0][0] <= t_cur:
            _, pu, pc, pd_, pe, pa, py = self.pending.popleft()
            self.tot_lbl += 1
            self.tot_pos += py
            self.prior = (self.tot_pos + 0.7) / (self.tot_lbl + 20.0)
            if pu >= 0:
                self.u_lbl[pu] += 1; self.u_pos[pu] += py
            if pd_ >= 0:
                self.dev_lbl[pd_] += 1; self.dev_pos[pd_] += py
            if pe >= 0:
                self.em_lbl[pe] += 1; self.em_pos[pe] += py
            if pa >= 0:
                self.ad_lbl[pa] += 1; self.ad_pos[pa] += py

        # Precompute time-of-day/week/month phases for this timestamp
        self.h_frac = (t_cur % DAY) * self.inv_day
        self.h_bin = int(self.h_frac * 24.0) % 24
        self.sh_now, self.ch_now = math.sin(self.two_pi * self.h_frac), math.cos(self.two_pi * self.h_frac)

        self.d_frac = (t_cur % (7.0 * DAY)) * self.inv_week
        self.d_bin = int(self.d_frac * 7.0) % 7
        self.sd_now, self.cd_now = math.sin(self.two_pi * self.d_frac), math.cos(self.two_pi * self.d_frac)

        self.m_frac = (t_cur % (30.0 * DAY)) * self.inv_month
        self.sm_now, self.cm_now = math.sin(self.two_pi * self.m_frac), math.cos(self.two_pi * self.m_frac)


    def featurize(self, idx, X):
        t_cur = self.times[idx]
        u = int(self.uid_id[idx])
        c = int(self.c1_id[idx])
        d = int(self.dev_id[idx])
        e = int(self.em_id[idx])
        a = int(self.ad_id[idx])
        val_amt = float(self.amt[idx])

        # --- Group A ---
        if u >= 0 and self.u_cnt[u] > 0:
            uc = int(self.u_cnt[u])
            msh, mch = self.u_sh[u] / uc, self.u_ch[u] / uc
            rh = math.hypot(msh, mch)
            u_h_al = (self.sh_now * msh + self.ch_now * mch) / (rh + 1e-6) if rh > 1e-6 else 0.0
            u_h_brk = 1.0 - (self.sh_now * msh + self.ch_now * mch)
            u_h_surp = -math.log((self.u_h_hist[u, self.h_bin] + 0.5) / (uc + 12.0))

            msd, mcd = self.u_sd[u] / uc, self.u_cd[u] / uc
            rd = math.hypot(msd, mcd)
            u_d_al = (self.sd_now * msd + self.cd_now * mcd) / (rd + 1e-6) if rd > 1e-6 else 0.0
            u_d_brk = 1.0 - (self.sd_now * msd + self.cd_now * mcd)
            u_d_surp = -math.log((self.u_d_hist[u, self.d_bin] + 0.5) / (uc + 3.5))

            msm, mcm = self.u_sm[u] / uc, self.u_cm[u] / uc
            rm = math.hypot(msm, mcm)
            u_m_al = (self.sm_now * msm + self.cm_now * mcm) / (rm + 1e-6) if rm > 1e-6 else 0.0
            u_m_brk = 1.0 - (self.sm_now * msm + self.cm_now * mcm)

            dt_u = max(0.0, t_cur - self.u_last_t[u])
            ldt_u = math.log1p(dt_u)
            udn = int(self.u_dt_n[u])
            if udn > 1:
                udm = self.u_dt_m[u]
                uds = math.sqrt(max(0.0, self.u_dt_m2[u] / udn))
                u_dt_cv = uds / (udm + 0.1)
                u_dt_z = (ldt_u - udm) / (uds + 0.25)
                u_dt_rat = math.log1p(dt_u / (math.expm1(min(udm, 18.0)) + 1.0))
            elif udn == 1:
                udm = self.u_dt_m[u]
                u_dt_cv = 0.0; u_dt_z = 0.0
                u_dt_rat = math.log1p(dt_u / (math.expm1(min(udm, 18.0)) + 1.0))
            else:
                u_dt_cv = 0.0; u_dt_z = 0.0; u_dt_rat = 0.0

            bkt = int(round(math.log1p(max(0.0, val_amt)) * 20.0))
            u_rep = self.u_amt_bkts[u].get(bkt, 0) / uc
        else:
            u_h_al = rh = u_h_brk = u_d_al = u_d_brk = u_m_al = u_m_brk = 0.0
            u_h_surp = math.log(24.0); u_d_surp = math.log(7.0)
            u_dt_cv = u_dt_z = u_dt_rat = u_rep = 0.0
            dt_u = 1e9

        if c >= 0 and self.c_cnt[c] > 0:
            cc = int(self.c_cnt[c])
            c_h_brk = 1.0 - (self.sh_now * (self.c_sh[c] / cc) + self.ch_now * (self.c_ch[c] / cc))
            c_h_surp = -math.log((self.c_h_hist[c, self.h_bin] + 0.5) / (cc + 12.0))
            c_d_brk = 1.0 - (self.sd_now * (self.c_sd[c] / cc) + self.cd_now * (self.c_cd[c] / cc))
            dt_c = max(0.0, t_cur - self.c_last_t[c])
            ldt_c = math.log1p(dt_c)
            cdn = int(self.c_dt_n[c])
            if cdn > 1:
                cdm = self.c_dt_m[c]
                cds = math.sqrt(max(0.0, self.c_dt_m2[c] / cdn))
                c_dt_cv = cds / (cdm + 0.1)
                c_dt_z = (ldt_c - cdm) / (cds + 0.25)
            else:
                c_dt_cv = 0.0; c_dt_z = 0.0
        else:
            c_h_brk = c_d_brk = c_dt_cv = c_dt_z = 0.0
            c_h_surp = math.log(24.0)

        X[0, 0:self.n_a] = (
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
        if u >= 0 and self.u_cnt[u] > 0:
            dq = self.u_ta_hist[u]
            while dq and (t_cur - dq[0][0]) > 60.0 * DAY:
                dq.popleft()
            u_mean_amt = self.u_amt_sum[u] / self.u_cnt[u]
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
            b_dt_small = math.log1p((t_cur - self.u_last_small_t[u]) * self.inv_day) if self.u_last_small_t[u] >= 0.0 else math.log1p(200.0)
            b_age = math.log1p((t_cur - self.u_first_t[u]) * self.inv_day)
            b_dorm = 1.0 if (self.u_cnt[u] >= 2 and dt_u > 14.0 * DAY) else 0.0
            b_over_first = math.log1p(val_amt / (self.u_first_amt[u] + 1.0))
        else:
            b_amt_over_min = 0.0
            b_dt_small = math.log1p(200.0)
            b_age = 0.0; b_dorm = 0.0; b_over_first = 0.0

        c_sp_1_14 = 0
        if c >= 0 and self.c_cnt[c] > 0:
            dqc = self.c_ta_hist[c]
            while dqc and (t_cur - dqc[0][0]) > 14.0 * DAY:
                dqc.popleft()
            c_sth = max(10.0, 0.25 * (self.c_amt_sum[c] / self.c_cnt[c]))
            for pt_h, pa_h in dqc:
                if DAY <= (t_cur - pt_h) <= 14.0 * DAY and pa_h <= c_sth:
                    c_sp_1_14 += 1

        # Delayed 30d risky entity contact for uid & card1
        b_u_dev_max = self.prior
        b_u_em_max = self.prior
        b_u_ad_max = self.prior
        b_c_dev_max = self.prior
        risky_dts = []
        n_risky = 0
        if u >= 0:
            for pd_ in self.u_devs[u]:
                fr = self._fr(int(self.dev_pos[pd_]), int(self.dev_lbl[pd_]), self.prior)
                if fr > b_u_dev_max:
                    b_u_dev_max = fr
                if self.dev_pos[pd_] > 0:
                    n_risky += 1
                    ft = self.u_ent_first_t.get((u, 0, pd_), t_cur)
                    risky_dts.append((t_cur - ft) * self.inv_day)
            for pe in self.u_ems[u]:
                fr = self._fr(int(self.em_pos[pe]), int(self.em_lbl[pe]), self.prior)
                if fr > b_u_em_max:
                    b_u_em_max = fr
                if self.em_pos[pe] > 0:
                    n_risky += 1
                    ft = self.u_ent_first_t.get((u, 1, pe), t_cur)
                    risky_dts.append((t_cur - ft) * self.inv_day)
            for pa in self.u_ads[u]:
                fr = self._fr(int(self.ad_pos[pa]), int(self.ad_lbl[pa]), self.prior)
                if fr > b_u_ad_max:
                    b_u_ad_max = fr
                if self.ad_pos[pa] > 0:
                    n_risky += 1
                    ft = self.u_ent_first_t.get((u, 2, pa), t_cur)
                    risky_dts.append((t_cur - ft) * self.inv_day)
        if c >= 0:
            for pd_ in self.c_devs[c]:
                fr = self._fr(int(self.dev_pos[pd_]), int(self.dev_lbl[pd_]), self.prior)
                if fr > b_c_dev_max:
                    b_c_dev_max = fr

        b_dt_first_risky = math.log1p(max(risky_dts)) if risky_dts else math.log1p(200.0)

        X[0, self.n_a : self.n_a + self.n_b] = (
            math.log1p(sp_1_14), math.log1p(sp_14_60),
            b_amt_over_min, b_dt_small,
            b_age, b_dorm, b_over_first,
            b_u_dev_max, b_u_em_max, b_u_ad_max, b_c_dev_max,
            b_dt_first_risky, math.log1p(n_risky), math.log1p(c_sp_1_14),
        )

        # --- Group C: 2-3 Hop Multi-Hop Graph Links ---
        def _ent_2hop(ulst: List[int], self_u: int) -> Tuple[float, float]:
            if not ulst:
                return self.prior, self.prior
            s_fr = 0.0; m_fr = 0.0; cnt_o = 0
            for ou in ulst:
                if ou == self_u:
                    continue
                fr = self._fr(int(self.u_pos[ou]), int(self.u_lbl[ou]), self.prior)
                s_fr += fr
                if fr > m_fr:
                    m_fr = fr
                cnt_o += 1
            if cnt_o == 0:
                return self.prior, self.prior
            return s_fr / cnt_o, m_fr

        c_dev_m, c_dev_x = _ent_2hop(self.dev_uids[d], u) if d >= 0 else (self.prior, self.prior)
        c_em_m, _ = _ent_2hop(self.em_uids[e], u) if e >= 0 else (self.prior, self.prior)
        c_ad_m, _ = _ent_2hop(self.ad_uids[a], u) if a >= 0 else (self.prior, self.prior)

        c_u2_dev = self.prior
        c_u2_em = self.prior
        c_u2_ad = self.prior
        h3_vals = []
        tot_reach = 0
        if u >= 0:
            for pd_ in self.u_devs[u]:
                m2, x2 = _ent_2hop(self.dev_uids[pd_], u)
                if x2 > c_u2_dev:
                    c_u2_dev = x2
                tot_reach += int(self.dev_deg[pd_])
                h3_vals.append(0.5 * self._fr(int(self.dev_pos[pd_]), int(self.dev_lbl[pd_]), self.prior) + 0.5 * m2)
            for pe in self.u_ems[u]:
                m2, x2 = _ent_2hop(self.em_uids[pe], u)
                if x2 > c_u2_em:
                    c_u2_em = x2
                h3_vals.append(0.5 * self._fr(int(self.em_pos[pe]), int(self.em_lbl[pe]), self.prior) + 0.5 * m2)
            for pa in self.u_ads[u]:
                m2, x2 = _ent_2hop(self.ad_uids[pa], u)
                if x2 > c_u2_ad:
                    c_u2_ad = x2
                tot_reach += int(self.ad_deg[pa])
                h3_vals.append(0.5 * self._fr(int(self.ad_pos[pa]), int(self.ad_lbl[pa]), self.prior) + 0.5 * m2)

        c_h3_m = sum(h3_vals) / len(h3_vals) if h3_vals else self.prior
        c_h3_x = max(h3_vals) if h3_vals else self.prior
        c_dev_deg = math.log1p(int(self.dev_deg[d])) if d >= 0 else 0.0
        c_ad_deg = math.log1p(int(self.ad_deg[a])) if a >= 0 else 0.0

        X[0, self.n_a + self.n_b :] = (
            c_dev_m, c_dev_x, c_em_m, c_ad_m,
            c_u2_dev, c_u2_em, c_u2_ad,
            c_h3_m, c_h3_x,
            c_dev_deg, c_ad_deg, math.log1p(tot_reach),
        )

        return X

    def update(self, idx):
        t_cur = self.times[idx]
        u = int(self.uid_id[idx])
        c = int(self.c1_id[idx])
        d = int(self.dev_id[idx])
        e = int(self.em_id[idx])
        a = int(self.ad_id[idx])
        val_amt = float(self.amt[idx])

        if u >= 0:
            if self.u_last_t[u] >= 0.0:
                ldt_u = math.log1p(max(0.0, t_cur - self.u_last_t[u]))
                self.u_dt_n[u] += 1
                dn = int(self.u_dt_n[u])
                dl = ldt_u - self.u_dt_m[u]
                self.u_dt_m[u] += dl / dn
                self.u_dt_m2[u] += dl * (ldt_u - self.u_dt_m[u])
            else:
                self.u_first_t[u] = t_cur
                self.u_first_amt[u] = val_amt
            self.u_last_t[u] = t_cur
            self.u_cnt[u] += 1
            self.u_amt_sum[u] += val_amt
            self.u_sh[u] += self.sh_now; self.u_ch[u] += self.ch_now
            self.u_sd[u] += self.sd_now; self.u_cd[u] += self.cd_now
            self.u_sm[u] += self.sm_now; self.u_cm[u] += self.cm_now
            self.u_h_hist[u, self.h_bin] += 1
            self.u_d_hist[u, self.d_bin] += 1
            bkt = int(round(math.log1p(max(0.0, val_amt)) * 20.0))
            self.u_amt_bkts[u][bkt] += 1
            self.u_ta_hist[u].append((t_cur, val_amt))
            if val_amt <= max(10.0, 0.25 * (self.u_amt_sum[u] / self.u_cnt[u])):
                self.u_last_small_t[u] = t_cur
            if d >= 0:
                self._add_bounded(self.u_devs[u], d, 16)
                if (u, 0, d) not in self.u_ent_first_t:
                    self.u_ent_first_t[(u, 0, d)] = t_cur
                if self._add_bounded(self.dev_uids[d], u, 24):
                    self.dev_deg[d] += 1
            if e >= 0:
                self._add_bounded(self.u_ems[u], e, 16)
                if (u, 1, e) not in self.u_ent_first_t:
                    self.u_ent_first_t[(u, 1, e)] = t_cur
                self._add_bounded(self.em_uids[e], u, 24)
            if a >= 0:
                self._add_bounded(self.u_ads[u], a, 16)
                if (u, 2, a) not in self.u_ent_first_t:
                    self.u_ent_first_t[(u, 2, a)] = t_cur
                if self._add_bounded(self.ad_uids[a], u, 24):
                    self.ad_deg[a] += 1

        if c >= 0:
            if self.c_last_t[c] >= 0.0:
                ldt_c = math.log1p(max(0.0, t_cur - self.c_last_t[c]))
                self.c_dt_n[c] += 1
                dn = int(self.c_dt_n[c])
                dl = ldt_c - self.c_dt_m[c]
                self.c_dt_m[c] += dl / dn
                self.c_dt_m2[c] += dl * (ldt_c - self.c_dt_m[c])
            self.c_last_t[c] = t_cur
            self.c_cnt[c] += 1
            self.c_amt_sum[c] += val_amt
            self.c_sh[c] += self.sh_now; self.c_ch[c] += self.ch_now
            self.c_sd[c] += self.sd_now; self.c_cd[c] += self.cd_now
            self.c_h_hist[c, self.h_bin] += 1
            self.c_ta_hist[c].append((t_cur, val_amt))
            if d >= 0:
                self._add_bounded(self.c_devs[c], d, 16)

        self.pending.append((t_cur + self.label_delay, u, c, d, e, a, int(self.y[idx])))


