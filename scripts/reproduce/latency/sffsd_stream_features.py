"""Streaming (one-transaction-at-a-time) versions of the S-FFSD feature extractors used by the
full RB-GNN+ architecture.

- SFFSDCausalStream: per-transaction form of run_sffsd_ablation.extract_sffsd_features
  (Layer 1 tabular + causal features). Same arithmetic, same read-then-update order.
- SFFSDLongRangeStream: per-transaction form of rg82-longrange/sffsd_longrange_features
  .compute_sffsd_longrange_features (Layer 3 T-GRAB A/B/C features).

Each exposes featurize(idx) -> features for row idx using only state from earlier rows, and
update(idx) -> fold row idx into the state. Verified identical to the batch extractors in
verify_stream_features.py.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Dict, Tuple

import numpy as np
import pandas as pd


class SFFSDCausalStream:
    def __init__(self, df: pd.DataFrame, train_end_idx: int, label_allowed_end_idx=None):
        if label_allowed_end_idx is None:
            label_allowed_end_idx = train_end_idx
        self.label_allowed_end_idx = label_allowed_end_idx
        self.times = df["Time"].to_numpy(dtype=np.float64)
        self.amounts = df["Amount"].to_numpy(dtype=np.float64)
        self.sources = df["Source"].astype(str).to_numpy()
        self.targets = df["Target"].astype(str).to_numpy()
        self.locs = df["Location"].astype(str).to_numpy()
        self.types = df["Type"].astype(str).to_numpy()
        self.labels = df["Labels"].to_numpy(dtype=np.int64)
        locs, types = self.locs, self.types
        loc_vc = pd.Series(locs[:train_end_idx]).value_counts()
        self.train_loc_map = {k: i + 1 for i, k in enumerate(loc_vc.index)}
        type_vc = pd.Series(types[:train_end_idx]).value_counts()
        self.train_type_map = {k: i + 1 for i, k in enumerate(type_vc.index)}
        tr_lbl = self.labels[:train_end_idx]
        tr_known = tr_lbl[tr_lbl < 2]
        self.train_prior = float((tr_known == 1).mean()) if len(tr_known) > 0 else 0.15
        self.loc_freq_map = pd.Series(locs[:train_end_idx]).value_counts(normalize=True).to_dict()
        self.type_freq_map = pd.Series(types[:train_end_idx]).value_counts(normalize=True).to_dict()
        self.tab_cols = ["amount", "log_amount", "amt_is_zero", "amt_frac", "amt_round10", "amt_round100",
                         "loc_id", "type_id", "loc_train_freq", "type_train_freq"]
        self.causal_names = [
            "src_past_cnt_log", "src_dt_last_log", "src_burst_100", "src_burst_1000", "src_burst_5000",
            "src_past_amt_mean_log", "src_amt_to_mean_ratio", "src_past_uniq_tgt_log", "src_past_uniq_loc_log",
            "src_past_uniq_type_log", "tgt_past_cnt_log", "tgt_dt_last_log", "tgt_burst_100", "tgt_burst_1000",
            "tgt_burst_5000", "tgt_past_amt_mean_log", "tgt_amt_to_mean_ratio", "tgt_past_uniq_src_log",
            "pair_past_cnt_log", "pair_dt_last_log", "pair_is_new", "loc_past_cnt_log", "loc_burst_1000",
            "type_past_cnt_log", "type_burst_1000", "src_tgt_deg_ratio", "src_past_fraud_rate",
            "tgt_past_fraud_rate", "loc_past_fraud_rate", "type_past_fraud_rate", "src_past_labeled_log",
            "tgt_past_labeled_log"]
        self.n_feat = len(self.tab_cols) + len(self.causal_names)
        self.src_cnt = defaultdict(int); self.src_amt_sum = defaultdict(float); self.src_last_t = {}
        self.src_times = defaultdict(deque); self.src_tgts = defaultdict(set)
        self.src_locs = defaultdict(set); self.src_types = defaultdict(set)
        self.tgt_cnt = defaultdict(int); self.tgt_amt_sum = defaultdict(float); self.tgt_last_t = {}
        self.tgt_times = defaultdict(deque); self.tgt_srcs = defaultdict(set)
        self.pair_cnt = defaultdict(int); self.pair_last_t = {}
        self.loc_cnt = defaultdict(int); self.loc_times = defaultdict(deque)
        self.type_cnt = defaultdict(int); self.type_times = defaultdict(deque)
        self.k_smooth = 10.0
        self.src_pos = defaultdict(int); self.src_lbl = defaultdict(int)
        self.tgt_pos = defaultdict(int); self.tgt_lbl = defaultdict(int)
        self.loc_pos = defaultdict(int); self.loc_lbl = defaultdict(int)
        self.type_pos = defaultdict(int); self.type_lbl = defaultdict(int)

    @staticmethod
    def _prune_and_count(dq: deque, t_now: float, max_win: float = 5000.0) -> Tuple[int, int, int]:
        while dq and (t_now - dq[0]) > max_win:
            dq.popleft()
        c5000 = len(dq)
        c1000 = 0
        c100 = 0
        for tv in reversed(dq):
            dt = t_now - tv
            if dt <= 1000.0:
                c1000 += 1
                if dt <= 100.0:
                    c100 += 1
            else:
                break
        return c100, c1000, c5000

    def featurize(self, idx: int, out: np.ndarray) -> np.ndarray:
        """Fill out[0, :] (float32, 42 cols) with tabular + causal features of row idx."""
        t_cur = self.times[idx]
        amt = self.amounts[idx]
        lc = self.locs[idx]
        tp = self.types[idx]
        out[0, 0] = amt
        out[0, 1] = math.log1p(amt if amt > 0.0 else 0.0)
        out[0, 2] = 1.0 if amt == 0.0 else 0.0
        out[0, 3] = amt - math.floor(amt)
        out[0, 4] = 1.0 if (abs(amt % 10.0) < 1e-6 and amt > 0) else 0.0
        out[0, 5] = 1.0 if (abs(amt % 100.0) < 1e-6 and amt > 0) else 0.0
        out[0, 6] = self.train_loc_map.get(lc, 0)
        out[0, 7] = self.train_type_map.get(tp, 0)
        out[0, 8] = self.loc_freq_map.get(lc, 0.0)
        out[0, 9] = self.type_freq_map.get(tp, 0.0)

        s = self.sources[idx]
        g = self.targets[idx]
        pr = (s, g)
        k_smooth = self.k_smooth
        train_prior = self.train_prior
        sc = self.src_cnt[s]
        tc = self.tgt_cnt[g]
        pc = self.pair_cnt[pr]
        s_dt = (t_cur - self.src_last_t[s]) if s in self.src_last_t else 1e5
        t_dt = (t_cur - self.tgt_last_t[g]) if g in self.tgt_last_t else 1e5
        p_dt = (t_cur - self.pair_last_t[pr]) if pr in self.pair_last_t else 1e5
        pcnt = self._prune_and_count
        sb100, sb1000, sb5000 = pcnt(self.src_times[s], t_cur, 5000.0)
        tb100, tb1000, tb5000 = pcnt(self.tgt_times[g], t_cur, 5000.0)
        _, lb1000, _ = pcnt(self.loc_times[lc], t_cur, 1000.0)
        _, tpb1000, _ = pcnt(self.type_times[tp], t_cur, 1000.0)
        s_mean = (self.src_amt_sum[s] / sc) if sc > 0 else 0.0
        t_mean = (self.tgt_amt_sum[g] / tc) if tc > 0 else 0.0
        s_deg = len(self.src_tgts[s])
        t_deg = len(self.tgt_srcs[g])
        s_fr = (self.src_pos[s] + k_smooth * train_prior) / (self.src_lbl[s] + k_smooth)
        t_fr = (self.tgt_pos[g] + k_smooth * train_prior) / (self.tgt_lbl[g] + k_smooth)
        l_fr = (self.loc_pos[lc] + k_smooth * train_prior) / (self.loc_lbl[lc] + k_smooth)
        tp_fr = (self.type_pos[tp] + k_smooth * train_prior) / (self.type_lbl[tp] + k_smooth)
        o = 10
        out[0, o + 0] = math.log1p(sc)
        out[0, o + 1] = math.log1p(s_dt)
        out[0, o + 2] = sb100
        out[0, o + 3] = sb1000
        out[0, o + 4] = sb5000
        out[0, o + 5] = math.log1p(s_mean)
        out[0, o + 6] = min(amt / (s_mean + 1.0), 1000.0)
        out[0, o + 7] = math.log1p(s_deg)
        out[0, o + 8] = math.log1p(len(self.src_locs[s]))
        out[0, o + 9] = math.log1p(len(self.src_types[s]))
        out[0, o + 10] = math.log1p(tc)
        out[0, o + 11] = math.log1p(t_dt)
        out[0, o + 12] = tb100
        out[0, o + 13] = tb1000
        out[0, o + 14] = tb5000
        out[0, o + 15] = math.log1p(t_mean)
        out[0, o + 16] = min(amt / (t_mean + 1.0), 1000.0)
        out[0, o + 17] = math.log1p(t_deg)
        out[0, o + 18] = math.log1p(pc)
        out[0, o + 19] = math.log1p(p_dt)
        out[0, o + 20] = 1.0 if pc == 0 else 0.0
        out[0, o + 21] = math.log1p(self.loc_cnt[lc])
        out[0, o + 22] = lb1000
        out[0, o + 23] = math.log1p(self.type_cnt[tp])
        out[0, o + 24] = tpb1000
        out[0, o + 25] = math.log1p(s_deg) - math.log1p(t_deg)
        out[0, o + 26] = s_fr
        out[0, o + 27] = t_fr
        out[0, o + 28] = l_fr
        out[0, o + 29] = tp_fr
        out[0, o + 30] = math.log1p(self.src_lbl[s])
        out[0, o + 31] = math.log1p(self.tgt_lbl[g])
        return out

    def update(self, idx: int) -> None:
        t_cur = self.times[idx]
        s = self.sources[idx]; g = self.targets[idx]; lc = self.locs[idx]; tp = self.types[idx]
        amt = self.amounts[idx]; pr = (s, g)
        self.src_cnt[s] += 1
        self.src_amt_sum[s] += amt
        self.src_last_t[s] = t_cur
        self.src_times[s].append(t_cur)
        self.src_tgts[s].add(g)
        self.src_locs[s].add(lc)
        self.src_types[s].add(tp)
        self.tgt_cnt[g] += 1
        self.tgt_amt_sum[g] += amt
        self.tgt_last_t[g] = t_cur
        self.tgt_times[g].append(t_cur)
        self.tgt_srcs[g].add(s)
        self.pair_cnt[pr] += 1
        self.pair_last_t[pr] = t_cur
        self.loc_cnt[lc] += 1
        self.loc_times[lc].append(t_cur)
        self.type_cnt[tp] += 1
        self.type_times[tp].append(t_cur)
        if idx < self.label_allowed_end_idx and self.labels[idx] < 2:
            y_val = int(self.labels[idx])
            self.src_lbl[s] += 1; self.src_pos[s] += y_val
            self.tgt_lbl[g] += 1; self.tgt_pos[g] += y_val
            self.loc_lbl[lc] += 1; self.loc_pos[lc] += y_val
            self.type_lbl[tp] += 1; self.type_pos[tp] += y_val


class SFFSDLongRangeStream:
    """Per-transaction form of compute_sffsd_longrange_features (label_delay=1000, train-only labels)."""

    def __init__(self, df: pd.DataFrame, train_end: int = 46728, label_delay: float = 1000.0):
        self.train_end = train_end
        self.label_delay = label_delay
        self.times = df["Time"].to_numpy(dtype=np.float64)
        self.amounts = df["Amount"].to_numpy(dtype=np.float64)
        self.sources = df["Source"].astype(str).to_numpy()
        self.targets = df["Target"].astype(str).to_numpy()
        self.locs = df["Location"].astype(str).to_numpy()
        self.types = df["Type"].astype(str).to_numpy()
        self.labels = df["Labels"].to_numpy(dtype=np.int64)
        self.prior = 0.15
        self.tot_pos = 0
        self.tot_lbl = 0
        self.k_sm = 10.0
        self.n_feat = 40
        self.src_cnt = defaultdict(int)
        self.src_last_t: Dict[str, float] = {}
        self.src_first_t: Dict[str, float] = {}
        self.src_dt_n = defaultdict(int); self.src_dt_m = defaultdict(float); self.src_dt_m2 = defaultdict(float)
        self.tgt_cnt = defaultdict(int)
        self.tgt_last_t: Dict[str, float] = {}
        self.tgt_dt_n = defaultdict(int); self.tgt_dt_m = defaultdict(float); self.tgt_dt_m2 = defaultdict(float)
        self.src_s1000 = defaultdict(float); self.src_c1000 = defaultdict(float)
        self.src_s5000 = defaultdict(float); self.src_c5000 = defaultdict(float)
        self.src_amt_m = defaultdict(float); self.src_amt_m2 = defaultdict(float)
        self.src_amt_buckets: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.src_loc_cnts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.src_type_cnts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.src_hist_ta: Dict[str, deque] = defaultdict(deque)
        self.src_last_small_t: Dict[str, float] = {}
        self.pending_labels: deque = deque()
        self.src_pos = defaultdict(int); self.src_lbl = defaultdict(int)
        self.tgt_pos = defaultdict(int); self.tgt_lbl = defaultdict(int)
        self.loc_pos = defaultdict(int); self.loc_lbl = defaultdict(int)
        self.src_tgts: Dict[str, List[str]] = defaultdict(list)
        self.src_tgts_set: Dict[str, set] = defaultdict(set)
        self.src_locs: Dict[str, List[str]] = defaultdict(list)
        self.tgt_srcs: Dict[str, List[str]] = defaultdict(list)
        self.tgt_srcs_set: Dict[str, set] = defaultdict(set)
        self.loc_srcs: Dict[str, List[str]] = defaultdict(list)
        self.src_tgt_first_t: Dict[Tuple[str, str], float] = {}
        self.tgt_r1: Dict[str, float] = {}
        self.src_r1: Dict[str, float] = {}
        self.loc_r1: Dict[str, float] = {}
        self.two_pi = 2.0 * math.pi
        self._last_phase_t = None
        self._phase = (0.0, 0.0, 0.0, 0.0)

    @staticmethod
    def _add_cap(lst: List[str], val: str, cap: int = 30) -> None:
        if val not in lst:
            if len(lst) >= cap:
                lst.pop(0)
            lst.append(val)

    def _fr(self, pos: int, lbl: int) -> float:
        return (pos + self.k_sm * self.prior) / (lbl + self.k_sm)

    def _resolve_pending(self, t_cur: float) -> None:
        pend = self.pending_labels
        while pend and pend[0][0] <= t_cur:
            _, ps, pt, pl, py = pend.popleft()
            self.tot_lbl += 1; self.tot_pos += py
            self.prior = (self.tot_pos + 1.5) / (self.tot_lbl + 10.0)
            self.src_lbl[ps] += 1; self.src_pos[ps] += py
            self.tgt_lbl[pt] += 1; self.tgt_pos[pt] += py
            self.loc_lbl[pl] += 1; self.loc_pos[pl] += py
            self.src_r1[ps] = self._fr(self.src_pos[ps], self.src_lbl[ps])
            self.tgt_r1[pt] = self._fr(self.tgt_pos[pt], self.tgt_lbl[pt])
            self.loc_r1[pl] = self._fr(self.loc_pos[pl], self.loc_lbl[pl])

    def begin(self, idx: int) -> None:
        """Per-timestamp step done before reading features (resolve delayed labels, phases)."""
        t_cur = self.times[idx]
        self._resolve_pending(t_cur)
        two_pi = self.two_pi
        ph1 = two_pi * (t_cur % 1000.0) / 1000.0
        ph5 = two_pi * (t_cur % 5000.0) / 5000.0
        self._phase = (math.sin(ph1), math.cos(ph1), math.sin(ph5), math.cos(ph5))

    def featurize(self, idx: int, X: np.ndarray) -> np.ndarray:
        """Fill X[0, :] (float32, 40 cols). Call begin(idx) first."""
        t_cur = self.times[idx]
        s1, c1, s5, c5 = self._phase
        prior = self.prior
        n_a = 16
        n_b = 12
        s = self.sources[idx]; g = self.targets[idx]; lc = self.locs[idx]; tp = self.types[idx]; amt = self.amounts[idx]
        sc = self.src_cnt[s]

        if s in self.src_last_t:
            dt_s = max(0.0, t_cur - self.src_last_t[s]); ldt_s = math.log1p(dt_s)
        else:
            dt_s = 1e5; ldt_s = math.log1p(1e5)

        dn_s = self.src_dt_n[s]
        dm_s = self.src_dt_m[s] if dn_s > 0 else ldt_s
        ds_s = math.sqrt(max(0.0, self.src_dt_m2[s] / dn_s)) if dn_s > 1 else 0.0
        cv_s = ds_s / (dm_s + 0.1) if dn_s > 1 else 0.0
        z_s = (ldt_s - dm_s) / (ds_s + 0.25) if dn_s > 1 else 0.0
        ratio_s = math.log1p(dt_s / (math.expm1(min(dm_s, 12.0)) + 1.0)) if dn_s > 0 else 0.0

        if g in self.tgt_last_t:
            ldt_t = math.log1p(max(0.0, t_cur - self.tgt_last_t[g]))
        else:
            ldt_t = math.log1p(1e5)
        dn_t = self.tgt_dt_n[g]
        dm_t = self.tgt_dt_m[g] if dn_t > 0 else ldt_t
        ds_t = math.sqrt(max(0.0, self.tgt_dt_m2[g] / dn_t)) if dn_t > 1 else 0.0
        cv_t = ds_t / (dm_t + 0.1) if dn_t > 1 else 0.0
        z_t = (ldt_t - dm_t) / (ds_t + 0.25) if dn_t > 1 else 0.0

        if sc > 0:
            ms1, mc1 = self.src_s1000[s] / sc, self.src_c1000[s] / sc
            r1_c = math.hypot(ms1, mc1)
            al1 = (s1 * ms1 + c1 * mc1) / (r1_c + 1e-6) if r1_c > 1e-6 else 0.0
            brk1 = 1.0 - (s1 * ms1 + c1 * mc1)
            ms5, mc5 = self.src_s5000[s] / sc, self.src_c5000[s] / sc
            r5_c = math.hypot(ms5, mc5)
            al5 = (s5 * ms5 + c5 * mc5) / (r5_c + 1e-6) if r5_c > 1e-6 else 0.0
            brk5 = 1.0 - (s5 * ms5 + c5 * mc5)
        else:
            r1_c = al1 = brk1 = al5 = brk5 = 0.0

        if sc > 1:
            as_s = math.sqrt(max(0.0, self.src_amt_m2[s] / sc))
            amt_z = (amt - self.src_amt_m[s]) / (as_s + 1.0)
        else:
            amt_z = 0.0
        bkt = int(round(math.log1p(max(0.0, amt)) * 10.0))
        rep_rate = self.src_amt_buckets[s].get(bkt, 0) / sc if sc > 0 else 0.0
        loc_surp = -math.log((self.src_loc_cnts[s].get(lc, 0) + 0.5) / (sc + 5.0))
        type_surp = -math.log((self.src_type_cnts[s].get(tp, 0) + 0.5) / (sc + 5.0))

        X[0, 0:n_a] = (
            dm_s, ds_s, cv_s, z_s, ratio_s, cv_t, z_t,
            al1, r1_c, brk1, al5, brk5, amt_z, rep_rate, loc_surp, type_surp,
        )

        dq = self.src_hist_ta[s]
        while dq and (t_cur - dq[0][0]) > 5000.0:
            dq.popleft()
        small_cnt = 0
        min_amt_win = 1e9
        small_thresh = max(20.0, 0.25 * (self.src_amt_m[s] if sc > 0 else 100.0))
        for pt_h, pa_h in dq:
            dt_h = t_cur - pt_h
            if 100.0 <= dt_h <= 5000.0:
                if pa_h < min_amt_win:
                    min_amt_win = pa_h
                if pa_h <= small_thresh:
                    small_cnt += 1
        amt_over_min = math.log1p(amt / (min_amt_win + 1.0)) if min_amt_win < 1e8 else 0.0
        dt_small = math.log1p(t_cur - self.src_last_small_t[s]) if s in self.src_last_small_t else math.log1p(1e5)
        acct_age = math.log1p(t_cur - self.src_first_t[s]) if s in self.src_first_t else 0.0
        dormancy = 1.0 if (sc >= 2 and dt_s > 5000.0) else 0.0

        s_tgts = self.src_tgts[s]
        if s_tgts:
            frs = [self.tgt_r1.get(gt, prior) for gt in s_tgts]
            max_t_fr = max(frs); mean_t_fr = sum(frs) / len(frs)
            risky_times = [t_cur - self.src_tgt_first_t[(s, gt)] for gt in s_tgts if self.tgt_pos[gt] > 0 and (s, gt) in self.src_tgt_first_t]
            dt_first_risky = math.log1p(max(risky_times)) if risky_times else math.log1p(1e5)
            n_risky_t = float(len(risky_times))
        else:
            max_t_fr = mean_t_fr = prior; dt_first_risky = math.log1p(1e5); n_risky_t = 0.0

        s_locs = self.src_locs[s]
        max_l_fr = max((self.loc_r1.get(ll, prior) for ll in s_locs), default=prior)

        t_srcs = self.tgt_srcs[g]
        if t_srcs:
            sfrs = [self.src_r1.get(ss, prior) for ss in t_srcs]
            max_s_fr = max(sfrs); mean_s_fr = sum(sfrs) / len(sfrs)
        else:
            max_s_fr = mean_s_fr = prior

        X[0, n_a: n_a + n_b] = (
            math.log1p(small_cnt), amt_over_min, dt_small, acct_age, dormancy,
            max_t_fr, mean_t_fr, max_l_fr, max_s_fr, mean_s_fr,
            dt_first_risky, math.log1p(n_risky_t),
        )

        if s_tgts:
            h2_vals = []; h2_degs = []; h3_vals = []
            for gt in s_tgts:
                nbr_s = self.tgt_srcs[gt]
                deg_gt = len(self.tgt_srcs_set[gt])
                h2_degs.append(deg_gt)
                if nbr_s:
                    tot_r = 0.0; cnt_r = 0
                    for ns in nbr_s:
                        if ns != s:
                            tot_r += self.src_r1.get(ns, prior)
                            cnt_r += 1
                    v2 = (tot_r / cnt_r) if cnt_r > 0 else prior
                    h2_vals.append(v2)
                    h3_vals.append(0.5 * self.tgt_r1.get(gt, prior) + 0.5 * v2)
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
                nbr_t = self.src_tgts[ns]
                th2_degs.append(len(self.src_tgts_set[ns]))
                if nbr_t:
                    v2t = sum(self.tgt_r1.get(nt, prior) for nt in nbr_t) / len(nbr_t)
                    th2_vals.append(v2t)
                    th3_vals.append(0.5 * self.src_r1.get(ns, prior) + 0.5 * v2t)
            c_t2_mean = sum(th2_vals) / len(th2_vals) if th2_vals else prior
            c_t2_max = max(th2_vals) if th2_vals else prior
            c_t3_mean = sum(th3_vals) / len(th3_vals) if th3_vals else prior
            c_t2_deg_mean = math.log1p(sum(th2_degs) / len(th2_degs))
        else:
            c_t2_mean = c_t2_max = c_t3_mean = prior
            c_t2_deg_mean = 0.0

        l_srcs = self.loc_srcs[lc]
        c_cur_loc_2hop = (sum(self.src_r1.get(ns, prior) for ns in l_srcs) / len(l_srcs)) if l_srcs else prior

        X[0, n_a + n_b:] = (
            c_s2_mean, c_s2_max, c_t2_mean, c_t2_max,
            c_s3_mean, c_s3_max, c_t3_mean,
            c_s2_deg_mean, c_s2_deg_max, c_t2_deg_mean,
            mean_s_fr, c_cur_loc_2hop,
        )
        return X

    def update(self, idx: int) -> None:
        t_cur = self.times[idx]
        s1, c1, s5, c5 = self._phase
        s = self.sources[idx]; g = self.targets[idx]; lc = self.locs[idx]; tp = self.types[idx]; amt = self.amounts[idx]

        if s in self.src_last_t:
            ldt_s = math.log1p(max(0.0, t_cur - self.src_last_t[s]))
            self.src_dt_n[s] += 1
            delta = ldt_s - self.src_dt_m[s]
            self.src_dt_m[s] += delta / self.src_dt_n[s]
            self.src_dt_m2[s] += delta * (ldt_s - self.src_dt_m[s])
        else:
            self.src_first_t[s] = t_cur
        self.src_last_t[s] = t_cur

        if g in self.tgt_last_t:
            ldt_t = math.log1p(max(0.0, t_cur - self.tgt_last_t[g]))
            self.tgt_dt_n[g] += 1
            delta = ldt_t - self.tgt_dt_m[g]
            self.tgt_dt_m[g] += delta / self.tgt_dt_n[g]
            self.tgt_dt_m2[g] += delta * (ldt_t - self.tgt_dt_m[g])
        self.tgt_last_t[g] = t_cur

        self.src_cnt[s] += 1; self.tgt_cnt[g] += 1
        delta_a = amt - self.src_amt_m[s]
        self.src_amt_m[s] += delta_a / self.src_cnt[s]
        self.src_amt_m2[s] += delta_a * (amt - self.src_amt_m[s])

        self.src_s1000[s] += s1; self.src_c1000[s] += c1
        self.src_s5000[s] += s5; self.src_c5000[s] += c5

        bkt = int(round(math.log1p(max(0.0, amt)) * 10.0))
        self.src_amt_buckets[s][bkt] += 1
        self.src_loc_cnts[s][lc] += 1
        self.src_type_cnts[s][tp] += 1

        self.src_hist_ta[s].append((t_cur, amt))
        if amt <= max(20.0, 0.25 * self.src_amt_m[s]):
            self.src_last_small_t[s] = t_cur

        self._add_cap(self.src_tgts[s], g, 30); self.src_tgts_set[s].add(g)
        self._add_cap(self.src_locs[s], lc, 30)
        self._add_cap(self.tgt_srcs[g], s, 30); self.tgt_srcs_set[g].add(s)
        self._add_cap(self.loc_srcs[lc], s, 30)
        if (s, g) not in self.src_tgt_first_t:
            self.src_tgt_first_t[(s, g)] = t_cur

        if idx < self.train_end and self.labels[idx] < 2:
            self.pending_labels.append((t_cur + self.label_delay, s, g, lc, int(self.labels[idx])))
