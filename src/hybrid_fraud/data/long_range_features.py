"""Strictly causal long-range temporal dependency features (T-GRAB A/B/C).

Inspired by Shenyang (Andy) Huang et al. T-GRAB benchmark (KDD 2026, arXiv:2507.10183),
separating long-range temporal dependencies from short-term recency:
  - Group A (Periodicity / Rhythm): circular phase alignment & rhythm-break over configured
    cycles, online inter-arrival regularity (CV, z-score, expected-vs-actual ratio), and
    amount repeat-bucket rhythm.
  - Group B (Delayed Cause-and-Effect): earlier small probe charges before the recency
    window, account age & dormancy wakeup, and delayed confirmed-fraud exposure of all
    past linked entities (strictly respecting label_delay).
  - Group C (Long-Range 2-3 Hop Graph Links): 2-hop and hop-decayed 3-hop confirmed-fraud
    exposure through shared entities, plus 2-hop structural degree & reach.

All features at timestamp t use strictly past rows (< t, tie-safe for equal timestamps)
and only labels resolved at or before t - label_delay, with a strictly causal running prior.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

MISSING_TOKENS = {"", "nan", "none", "null", "missing", "unknown", "-1"}


@dataclass(frozen=True)
class LongRangeFeatureConfig:
    """Configuration for strictly causal long-range A/B/C feature extraction."""

    enabled_groups: Tuple[str, ...] = ("A", "B", "C")
    label_delay: float = 2_592_000.0  # 30 days in seconds (e.g. 1000.0 on step-indexed S-FFSD)
    max_hops: int = 3
    cycle_periods: Tuple[float, ...] = (86_400.0, 604_800.0, 2_592_000.0)
    probe_window_min: float = 86_400.0
    probe_window_max: float = 1_209_600.0
    dormancy_threshold: float = 1_209_600.0
    small_probe_floor: float = 10.0
    small_probe_ratio: float = 0.25
    smoothing_k: float = 20.0
    init_prior: float = 0.035
    max_neighbors_per_entity: int = 24
    label_allowed_end_idx: Optional[int] = None

    def __post_init__(self) -> None:
        valid = {"A", "B", "C"}
        if not self.enabled_groups or any(g not in valid for g in self.enabled_groups):
            raise ValueError(f"enabled_groups must be a non-empty subset of {sorted(valid)}")
        if self.label_delay < 0.0:
            raise ValueError("label_delay must be >= 0")
        if self.max_hops not in (2, 3):
            raise ValueError("max_hops must be 2 or 3")
        if any(p <= 0.0 for p in self.cycle_periods):
            raise ValueError("all cycle_periods must be > 0")
        if self.max_neighbors_per_entity < 1:
            raise ValueError("max_neighbors_per_entity must be >= 1")


@dataclass
class LongRangeFeatureResult:
    """Output of extract_long_range_features."""

    features: np.ndarray
    feature_names: List[str]
    group_indices: Dict[str, List[int]]


def _encode_entity(arr: Sequence[Any]) -> Tuple[np.ndarray, int]:
    """Map an entity sequence to compact int32 IDs (0..M-1), with -1 for missing values."""
    mapping: Dict[str, int] = {}
    out = np.full(len(arr), -1, dtype=np.int32)
    nxt = 0
    for i, raw in enumerate(arr):
        s = "" if raw is None else str(raw).strip()
        if not s or s.lower() in MISSING_TOKENS:
            continue
        eid = mapping.get(s)
        if eid is None:
            eid = nxt
            mapping[s] = eid
            nxt += 1
        out[i] = eid
    return out, nxt


def _add_bounded(lst: List[int], val: int, cap: int) -> bool:
    if val in lst:
        return False
    if len(lst) >= cap:
        lst.pop(0)
    lst.append(val)
    return True


def extract_long_range_features(
    times: Sequence[float],
    amounts: Sequence[float],
    primary_entity: Sequence[Any],
    linked_entities: Mapping[str, Sequence[Any]],
    labels: Optional[Sequence[int]] = None,
    config: Optional[LongRangeFeatureConfig] = None,
) -> LongRangeFeatureResult:
    """Extract strictly past-only long-range A/B/C features in a single chronological pass."""
    cfg = config or LongRangeFeatureConfig()
    t_arr = np.asarray(times, dtype=np.float64)
    amt_arr = np.asarray(amounts, dtype=np.float64)
    n = len(t_arr)
    if n == 0:
        return LongRangeFeatureResult(np.zeros((0, 0), dtype=np.float32), [], {})
    if len(amt_arr) != n or len(primary_entity) != n:
        raise ValueError("times, amounts, and primary_entity must have equal length.")
    if n > 1 and np.any(np.diff(t_arr) < 0.0):
        raise ValueError("times must be sorted in non-decreasing chronological order.")

    if labels is None:
        y_arr = np.full(n, -1, dtype=np.int32)
    else:
        y_arr = np.asarray(labels, dtype=np.int32)
        if len(y_arr) != n:
            raise ValueError("labels must have the same length as times.")

    u_id, n_u = _encode_entity(primary_entity)
    rel_names = list(linked_entities.keys())
    rel_ids: List[np.ndarray] = []
    rel_sizes: List[int] = []
    for rname in rel_names:
        seq = linked_entities[rname]
        if len(seq) != n:
            raise ValueError(f"linked_entities[{rname!r}] must have length {n}.")
        rid, rsz = _encode_entity(seq)
        rel_ids.append(rid)
        rel_sizes.append(rsz)

    groups_set = set(cfg.enabled_groups)
    n_cyc = len(cfg.cycle_periods)

    names_a: List[str] = []
    if "A" in groups_set:
        for ci in range(n_cyc):
            names_a.extend([f"A_cyc{ci}_align", f"A_cyc{ci}_conc", f"A_cyc{ci}_break"])
        names_a.extend(
            [
                "A_dt_mean_log",
                "A_dt_std_log",
                "A_dt_cv",
                "A_dt_z",
                "A_dt_exp_actual_ratio",
                "A_amt_z",
                "A_amt_repeat_rate",
            ]
        )

    names_b: List[str] = []
    if "B" in groups_set:
        names_b.extend(
            [
                "B_small_probe_cnt",
                "B_amt_over_min_probe",
                "B_dt_since_small_probe_log",
                "B_acct_age_log",
                "B_dormancy_wakeup",
                "B_amt_over_first_log",
                "B_past_linked_max_fr_del",
                "B_past_linked_mean_fr_del",
                "B_dt_first_risky_contact_log",
                "B_n_risky_contacts_log",
            ]
        )

    names_c: List[str] = []
    if "C" in groups_set:
        names_c.extend(
            [
                "C_cur_linked_2hop_fr_mean",
                "C_cur_linked_2hop_fr_max",
                "C_past_linked_2hop_fr_max",
                "C_cur_linked_2hop_deg_log",
                "C_past_linked_2hop_reach_log",
            ]
        )
        if cfg.max_hops >= 3:
            names_c.extend(["C_3hop_risk_mean", "C_3hop_risk_max"])

    all_names = names_a + names_b + names_c
    n_a, n_b, n_c = len(names_a), len(names_b), len(names_c)
    group_indices: Dict[str, List[int]] = {}
    offset = 0
    if n_a:
        group_indices["A"] = list(range(offset, offset + n_a))
        offset += n_a
    if n_b:
        group_indices["B"] = list(range(offset, offset + n_b))
        offset += n_b
    if n_c:
        group_indices["C"] = list(range(offset, offset + n_c))

    X = np.zeros((n, len(all_names)), dtype=np.float32)

    k_sm = float(cfg.smoothing_k)
    init_prior = float(cfg.init_prior)
    prior = init_prior
    tot_pos = 0
    tot_lbl = 0

    u_cnt = np.zeros(n_u, dtype=np.int32)
    u_last_t = np.full(n_u, -1.0, dtype=np.float64)
    u_first_t = np.full(n_u, -1.0, dtype=np.float64)
    u_first_amt = np.zeros(n_u, dtype=np.float64)
    u_dt_n = np.zeros(n_u, dtype=np.int32)
    u_dt_m = np.zeros(n_u, dtype=np.float64)
    u_dt_m2 = np.zeros(n_u, dtype=np.float64)
    u_amt_m = np.zeros(n_u, dtype=np.float64)
    u_amt_m2 = np.zeros(n_u, dtype=np.float64)
    u_sin = np.zeros((n_u, n_cyc), dtype=np.float64)
    u_cos = np.zeros((n_u, n_cyc), dtype=np.float64)
    u_amt_bkts: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))

    u_ta_hist: Dict[int, deque] = defaultdict(deque)
    u_last_small_t = np.full(n_u, -1.0, dtype=np.float64)

    pending: deque = deque()
    u_pos = np.zeros(n_u, dtype=np.int32)
    u_lbl = np.zeros(n_u, dtype=np.int32)
    rel_pos = [np.zeros(sz, dtype=np.int32) for sz in rel_sizes]
    rel_lbl = [np.zeros(sz, dtype=np.int32) for sz in rel_sizes]

    cap = int(cfg.max_neighbors_per_entity)
    u_linked: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    u_linked_first_t: Dict[Tuple[int, int, int], float] = {}
    rel_uids: List[Dict[int, List[int]]] = [defaultdict(list) for _ in rel_names]
    rel_deg = [np.zeros(sz, dtype=np.int32) for sz in rel_sizes]

    def _fr(pos: int, lbl: int, pr: float) -> float:
        return (pos + k_sm * pr) / (lbl + k_sm)

    two_pi = 2.0 * math.pi
    periods = cfg.cycle_periods
    allowed_end = n if cfg.label_allowed_end_idx is None else int(cfg.label_allowed_end_idx)
    max_probe_win = float(cfg.probe_window_max)
    min_probe_win = float(cfg.probe_window_min)
    dorm_th = float(cfg.dormancy_threshold)
    sp_floor = float(cfg.small_probe_floor)
    sp_ratio = float(cfg.small_probe_ratio)

    i = 0
    while i < n:
        t_cur = float(t_arr[i])
        j = i + 1
        while j < n and t_arr[j] == t_cur:
            j += 1

        while pending and pending[0][0] <= t_cur:
            _, pu, p_rels, py = pending.popleft()
            tot_lbl += 1
            tot_pos += py
            prior = (tot_pos + k_sm * init_prior) / (tot_lbl + k_sm)
            if pu >= 0:
                u_lbl[pu] += 1
                u_pos[pu] += py
            for r_idx, reid in enumerate(p_rels):
                if reid >= 0:
                    rel_lbl[r_idx][reid] += 1
                    rel_pos[r_idx][reid] += py

        sin_now = [math.sin(two_pi * (t_cur % p) / p) for p in periods]
        cos_now = [math.cos(two_pi * (t_cur % p) / p) for p in periods]

        for idx in range(i, j):
            u = int(u_id[idx])
            val_amt = float(amt_arr[idx])
            uc = int(u_cnt[u]) if u >= 0 else 0
            dt_u = max(0.0, t_cur - u_last_t[u]) if (u >= 0 and u_last_t[u] >= 0.0) else -1.0

            col = 0
            if n_a:
                for ci in range(n_cyc):
                    if uc > 0:
                        ms = u_sin[u, ci] / uc
                        mc = u_cos[u, ci] / uc
                        r_c = math.hypot(ms, mc)
                        dot = sin_now[ci] * ms + cos_now[ci] * mc
                        al = dot / (r_c + 1e-6) if r_c > 1e-6 else 0.0
                        brk = 1.0 - dot
                    else:
                        al = r_c = brk = 0.0
                    X[idx, col] = al
                    X[idx, col + 1] = r_c
                    X[idx, col + 2] = brk
                    col += 3

                if u >= 0 and dt_u >= 0.0:
                    ldt = math.log1p(dt_u)
                    dn = int(u_dt_n[u])
                    if dn > 1:
                        dm = u_dt_m[u]
                        ds = math.sqrt(max(0.0, u_dt_m2[u] / dn))
                        cv = ds / (dm + 0.1)
                        dz = (ldt - dm) / (ds + 0.25)
                        rat = math.log1p(dt_u / (math.expm1(min(dm, 18.0)) + 1.0))
                    elif dn == 1:
                        dm = u_dt_m[u]
                        ds = cv = dz = 0.0
                        rat = math.log1p(dt_u / (math.expm1(min(dm, 18.0)) + 1.0))
                    else:
                        dm = ldt
                        ds = cv = dz = rat = 0.0
                else:
                    dm = ds = cv = dz = rat = 0.0

                if uc > 1:
                    amt_sd = math.sqrt(max(0.0, u_amt_m2[u] / uc))
                    amt_z = (val_amt - u_amt_m[u]) / (amt_sd + 1.0)
                else:
                    amt_z = 0.0

                if uc > 0:
                    bkt = int(round(math.log1p(max(0.0, val_amt)) * 10.0))
                    rep = u_amt_bkts[u].get(bkt, 0) / uc
                else:
                    rep = 0.0

                X[idx, col : col + 7] = (dm, ds, cv, dz, rat, amt_z, rep)
                col += 7

            if n_b:
                sp_cnt = 0
                min_amt = 1e12
                if u >= 0 and uc > 0:
                    dq = u_ta_hist[u]
                    while dq and (t_cur - dq[0][0]) > max_probe_win:
                        dq.popleft()
                    sth = max(sp_floor, sp_ratio * u_amt_m[u])
                    for pt_h, pa_h in dq:
                        dt_h = t_cur - pt_h
                        if min_probe_win <= dt_h <= max_probe_win:
                            if pa_h < min_amt:
                                min_amt = pa_h
                            if pa_h <= sth:
                                sp_cnt += 1
                    amt_over_min = math.log1p(val_amt / (min_amt + 1.0)) if min_amt < 1e11 else 0.0
                    dt_sp = (
                        math.log1p(max(0.0, t_cur - u_last_small_t[u]))
                        if u_last_small_t[u] >= 0.0
                        else 0.0
                    )
                    age = math.log1p(max(0.0, t_cur - u_first_t[u]))
                    dorm = 1.0 if (uc >= 2 and dt_u > dorm_th) else 0.0
                    over_first = math.log1p(val_amt / (u_first_amt[u] + 1.0))
                else:
                    amt_over_min = dt_sp = age = dorm = over_first = 0.0

                past_links = u_linked[u] if u >= 0 else []
                if past_links:
                    frs = []
                    risky_dts = []
                    for r_idx, reid in past_links:
                        fr = _fr(int(rel_pos[r_idx][reid]), int(rel_lbl[r_idx][reid]), prior)
                        frs.append(fr)
                        if rel_pos[r_idx][reid] > 0:
                            ft = u_linked_first_t.get((u, r_idx, reid), t_cur)
                            risky_dts.append(max(0.0, t_cur - ft))
                    max_fr = max(frs)
                    mean_fr = sum(frs) / len(frs)
                    dt_first_risky = math.log1p(max(risky_dts)) if risky_dts else 0.0
                    n_risky = math.log1p(len(risky_dts))
                else:
                    max_fr = mean_fr = prior
                    dt_first_risky = n_risky = 0.0

                X[idx, col : col + 10] = (
                    math.log1p(sp_cnt),
                    amt_over_min,
                    dt_sp,
                    age,
                    dorm,
                    over_first,
                    max_fr,
                    mean_fr,
                    dt_first_risky,
                    n_risky,
                )
                col += 10

            if n_c:

                def _ent_2hop(r_idx: int, reid: int, self_u: int, pr: float) -> Tuple[float, float]:
                    ulst = rel_uids[r_idx].get(reid)
                    if not ulst:
                        return pr, pr
                    s_fr = 0.0
                    m_fr = 0.0
                    cnt_o = 0
                    for ou in ulst:
                        if ou == self_u:
                            continue
                        fr = _fr(int(u_pos[ou]), int(u_lbl[ou]), pr)
                        s_fr += fr
                        if fr > m_fr:
                            m_fr = fr
                        cnt_o += 1
                    if cnt_o == 0:
                        return pr, pr
                    return s_fr / cnt_o, m_fr

                cur_means = []
                cur_maxes = []
                cur_degs = 0
                for r_idx in range(len(rel_names)):
                    reid = int(rel_ids[r_idx][idx])
                    if reid >= 0:
                        m2, x2 = _ent_2hop(r_idx, reid, u, prior)
                        cur_means.append(m2)
                        cur_maxes.append(x2)
                        cur_degs += int(rel_deg[r_idx][reid])
                c_cur_m = sum(cur_means) / len(cur_means) if cur_means else prior
                c_cur_x = max(cur_maxes) if cur_maxes else prior
                c_cur_deg = math.log1p(cur_degs)

                past_links = u_linked[u] if u >= 0 else []
                past_2hop_max = prior
                tot_reach = 0
                h3_vals = []
                for r_idx, reid in past_links:
                    m2, x2 = _ent_2hop(r_idx, reid, u, prior)
                    if x2 > past_2hop_max:
                        past_2hop_max = x2
                    tot_reach += int(rel_deg[r_idx][reid])
                    if cfg.max_hops >= 3:
                        r1 = _fr(int(rel_pos[r_idx][reid]), int(rel_lbl[r_idx][reid]), prior)
                        h3_vals.append(0.5 * r1 + 0.5 * m2)

                X[idx, col : col + 5] = (
                    c_cur_m,
                    c_cur_x,
                    past_2hop_max,
                    c_cur_deg,
                    math.log1p(tot_reach),
                )
                col += 5
                if cfg.max_hops >= 3:
                    c_h3_m = sum(h3_vals) / len(h3_vals) if h3_vals else prior
                    c_h3_x = max(h3_vals) if h3_vals else prior
                    X[idx, col] = c_h3_m
                    X[idx, col + 1] = c_h3_x
                    col += 2

        for idx in range(i, j):
            u = int(u_id[idx])
            val_amt = float(amt_arr[idx])
            row_rels = tuple(int(rel_ids[r_idx][idx]) for r_idx in range(len(rel_names)))

            if u >= 0:
                if u_last_t[u] >= 0.0:
                    ldt = math.log1p(max(0.0, t_cur - u_last_t[u]))
                    u_dt_n[u] += 1
                    dn = int(u_dt_n[u])
                    dl = ldt - u_dt_m[u]
                    u_dt_m[u] += dl / dn
                    u_dt_m2[u] += dl * (ldt - u_dt_m[u])
                else:
                    u_first_t[u] = t_cur
                    u_first_amt[u] = val_amt
                u_last_t[u] = t_cur
                u_cnt[u] += 1
                uc_new = int(u_cnt[u])

                da = val_amt - u_amt_m[u]
                u_amt_m[u] += da / uc_new
                u_amt_m2[u] += da * (val_amt - u_amt_m[u])

                for ci in range(n_cyc):
                    u_sin[u, ci] += sin_now[ci]
                    u_cos[u, ci] += cos_now[ci]

                bkt = int(round(math.log1p(max(0.0, val_amt)) * 10.0))
                u_amt_bkts[u][bkt] += 1

                if n_b:
                    u_ta_hist[u].append((t_cur, val_amt))
                    if val_amt <= max(sp_floor, sp_ratio * u_amt_m[u]):
                        u_last_small_t[u] = t_cur

                if n_b or n_c:
                    for r_idx, reid in enumerate(row_rels):
                        if reid >= 0:
                            pair = (r_idx, reid)
                            if pair not in u_linked[u]:
                                if len(u_linked[u]) >= cap:
                                    u_linked[u].pop(0)
                                u_linked[u].append(pair)
                            if (u, r_idx, reid) not in u_linked_first_t:
                                u_linked_first_t[(u, r_idx, reid)] = t_cur
                            if _add_bounded(rel_uids[r_idx][reid], u, cap):
                                rel_deg[r_idx][reid] += 1

            yv = int(y_arr[idx])
            if idx < allowed_end and yv in (0, 1):
                pending.append((t_cur + float(cfg.label_delay), u, row_rels, yv))

        i = j

    return LongRangeFeatureResult(features=X, feature_names=all_names, group_indices=group_indices)


def verify_long_range_feature_causality(
    times: Sequence[float],
    amounts: Sequence[float],
    primary_entity: Sequence[Any],
    linked_entities: Mapping[str, Sequence[Any]],
    labels: Sequence[int],
    probe_idx: int,
    config: Optional[LongRangeFeatureConfig] = None,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Leak Gate 1F: verify strict future-perturbation and label-delay invariance."""
    cfg = config or LongRangeFeatureConfig()
    rng = np.random.default_rng(seed)
    t_arr = np.asarray(times, dtype=np.float64)
    amt_arr = np.asarray(amounts, dtype=np.float64)
    y_arr = np.asarray(labels, dtype=np.int32)
    n = len(t_arr)
    if probe_idx <= 0 or probe_idx >= n - 1:
        raise ValueError("probe_idx must satisfy 0 < probe_idx < len(times) - 1")

    orig = extract_long_range_features(t_arr, amt_arr, primary_entity, linked_entities, y_arr, cfg)

    amt_fut = amt_arr.copy()
    amt_fut[probe_idx + 1 :] = rng.uniform(1.0, 5000.0, size=n - probe_idx - 1)
    y_fut = y_arr.copy()
    y_fut[probe_idx + 1 :] = rng.integers(0, 2, size=n - probe_idx - 1)
    fut = extract_long_range_features(t_arr, amt_fut, primary_entity, linked_entities, y_fut, cfg)
    max_fut_delta = float(
        np.max(np.abs(fut.features[: probe_idx + 1] - orig.features[: probe_idx + 1]))
    )

    t_probe = float(t_arr[probe_idx])
    y_del = y_arr.copy()
    in_delay = t_arr > (t_probe - float(cfg.label_delay))
    known_in_delay = in_delay & ((y_del == 0) | (y_del == 1))
    y_del[known_in_delay] = 1 - y_del[known_in_delay]
    delayed = extract_long_range_features(
        t_arr, amt_arr, primary_entity, linked_entities, y_del, cfg
    )
    max_del_delta = float(np.max(np.abs(delayed.features[probe_idx] - orig.features[probe_idx])))

    return {
        "passed": bool(max_fut_delta == 0.0 and max_del_delta == 0.0),
        "max_future_delta": max_fut_delta,
        "max_label_delay_delta": max_del_delta,
        "probe_idx": int(probe_idx),
        "label_delay": float(cfg.label_delay),
    }
