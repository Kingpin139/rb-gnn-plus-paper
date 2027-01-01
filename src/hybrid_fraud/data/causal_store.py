"""
Unified offline/online dual-clock causal entity feature store for IEEE-CIS.

Enforces the two-clock data contract across training, evaluation, and live serving:
* Activity clock (event_time < t): counts, Welford mean/std, z-score, ratio, recency,
  sliding 1h / 24h / 7d count & amount sums, and distinct shared-entity counts so far.
* Outcome clock (label_available_at < t): smoothed causal fraud rate
  (confirmed_frauds + k * prior_rate) / (resolved_labels + k) where prior_rate is
  computed strictly from globally resolved labels before t (never the full training prior).
  When no global prior exists yet, fraud_te is NaN (explicit missing fallback).
  resolved_labels is exposed as a separate feature.

Usage (identical offline and online):
    snap = history.snapshot(t)
    feats = history.featurize_group(group_df, t)
    history.update(group_df, labels=..., label_available_at=...)
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from .ieee_cis import AMOUNT_COL, ID_COL, TIME_COL, _key_series, entity_keys

ENTITY_KEY_VERSION = "ieee-cis-v1-card1_addr1_d1"

DEFAULT_ENTITIES: Tuple[Tuple[str, str], ...] = (
    ("uid", "uses_card"),
    ("card1", "card1"),
    ("address", "at_address"),
    ("p_email", "p_email"),
    ("r_email", "r_email"),
    ("device", "uses_device"),
)

WINDOW_ENTITIES: Tuple[str, ...] = ("card1", "device", "p_email")
WINDOWS_SECS: Tuple[Tuple[str, float], ...] = (
    ("1h", 3600.0),
    ("24h", 86400.0),
    ("7d", 604800.0),
)

DIVERSITY_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("card1", "device", "card1_distinct_devices_past"),
    ("card1", "p_email", "card1_distinct_emails_past"),
    ("device", "card1", "device_distinct_cards_past"),
    ("p_email", "card1", "p_email_distinct_cards_past"),
)


@dataclass(frozen=True)
class CausalSnapshot:
    """Read-only summary of the causal state strictly before timestamp t."""

    cutoff_time: float
    global_resolved_labels: int
    global_confirmed_frauds: float
    prior_rate: Optional[float]


def _extract_entity_arrays(
    df: pd.DataFrame, card_key: str, entities: Sequence[Tuple[str, str]]
) -> Dict[str, np.ndarray]:
    keys: Dict[str, pd.Series] = entity_keys(df, card_key)
    keys["card1"] = _key_series(df, ["card1"])
    out: Dict[str, np.ndarray] = {}
    for prefix, rel in entities:
        s = keys[rel]
        out[prefix] = s.to_numpy(dtype=object, copy=False)
    return out


def _is_valid_key(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    if pd.isna(val):
        return False
    return str(val) != ""


class DualClockEntityHistory:
    """Single causal state engine for offline chronological featurization and online serving."""

    def __init__(
        self,
        *,
        card_key: str = "card1_addr1_d1",
        smoothing_k: float = 20.0,
        label_policy: str = "label_free",
        entities: Sequence[Tuple[str, str]] = DEFAULT_ENTITIES,
    ) -> None:
        if smoothing_k <= 0:
            raise ValueError("smoothing_k must be positive.")
        self.card_key = card_key
        self.smoothing_k = float(smoothing_k)
        self.label_policy = str(label_policy)
        self.entities = tuple(entities)

        self._act: Dict[str, Dict[str, List[float]]] = {p: {} for p, _ in self.entities}
        self._win_1h: Dict[str, Dict[str, Deque[Tuple[float, float]]]] = {
            p: {} for p in WINDOW_ENTITIES
        }
        self._win_24h: Dict[str, Dict[str, Deque[Tuple[float, float]]]] = {
            p: {} for p in WINDOW_ENTITIES
        }
        self._win_7d: Dict[str, Dict[str, Deque[Tuple[float, float]]]] = {
            p: {} for p in WINDOW_ENTITIES
        }
        self._win_sum_1h: Dict[str, Dict[str, float]] = {p: {} for p in WINDOW_ENTITIES}
        self._win_sum_24h: Dict[str, Dict[str, float]] = {p: {} for p in WINDOW_ENTITIES}
        self._win_sum_7d: Dict[str, Dict[str, float]] = {p: {} for p in WINDOW_ENTITIES}
        self._div: Dict[str, Dict[str, Set[str]]] = {name: {} for _, _, name in DIVERSITY_PAIRS}

        self._resolved: Dict[str, Dict[str, List[float]]] = {p: {} for p, _ in self.entities}
        self._global_resolved: int = 0
        self._global_frauds: float = 0.0
        self._pending_heap: List[Tuple[float, int, float, Tuple[Tuple[str, str], ...]]] = []
        self._heap_seq: int = 0

        self._seen_ids: Set[Any] = set()
        self._last_time: float = -math.inf

    @property
    def history_feature_names(self) -> List[str]:
        names: List[str] = []
        for prefix, _ in self.entities:
            names.extend(
                [
                    f"{prefix}_cnt_past",
                    f"{prefix}_amt_mean_past",
                    f"{prefix}_amt_std_past",
                    f"{prefix}_amt_zscore",
                    f"{prefix}_amt_ratio",
                    f"{prefix}_secs_since_last",
                ]
            )
        for prefix in WINDOW_ENTITIES:
            for wname, _ in WINDOWS_SECS:
                names.extend([f"{prefix}_cnt_{wname}", f"{prefix}_amt_sum_{wname}"])
        for _, _, dname in DIVERSITY_PAIRS:
            names.append(dname)
        return names

    @property
    def outcome_feature_names(self) -> List[str]:
        names: List[str] = []
        for prefix, _ in self.entities:
            names.extend([f"{prefix}_fraud_te", f"{prefix}_resolved_labels"])
        return names

    @property
    def all_feature_names(self) -> List[str]:
        return self.history_feature_names + self.outcome_feature_names

    def metadata(self) -> Dict[str, Any]:
        return {
            "entity_key_version": ENTITY_KEY_VERSION,
            "card_key": self.card_key,
            "smoothing_k": self.smoothing_k,
            "label_policy": self.label_policy,
            "data_cutoff": None if math.isinf(self._last_time) else float(self._last_time),
            "history_feature_names": self.history_feature_names,
            "outcome_feature_names": self.outcome_feature_names,
            "global_resolved_labels": self._global_resolved,
        }

    def _materialize_labels_before(self, t: float) -> None:
        while self._pending_heap and self._pending_heap[0][0] < t:
            _, _, y_val, ent_pairs = heapq.heappop(self._pending_heap)
            self._global_resolved += 1
            self._global_frauds += y_val
            for prefix, k_str in ent_pairs:
                st = self._resolved[prefix].get(k_str)
                if st is None:
                    self._resolved[prefix][k_str] = [1.0, y_val]
                else:
                    st[0] += 1.0
                    st[1] += y_val

    def _prune_window(
        self,
        dq_map: Dict[str, Deque[Tuple[float, float]]],
        sum_map: Dict[str, float],
        k_str: str,
        cutoff: float,
    ) -> Tuple[int, float]:
        dq = dq_map.get(k_str)
        if not dq:
            return 0, 0.0
        s = sum_map.get(k_str, 0.0)
        while dq and dq[0][0] < cutoff:
            _, old_a = dq.popleft()
            s -= old_a
        if not dq:
            s = 0.0
        sum_map[k_str] = s
        return len(dq), s

    def snapshot(self, t: float) -> CausalSnapshot:
        t_val = float(t)
        self._materialize_labels_before(t_val)
        prior = (self._global_frauds / self._global_resolved) if self._global_resolved > 0 else None
        return CausalSnapshot(
            cutoff_time=t_val,
            global_resolved_labels=self._global_resolved,
            global_confirmed_frauds=self._global_frauds,
            prior_rate=prior,
        )

    def featurize_group(
        self,
        group_df: pd.DataFrame,
        t: float,
        *,
        include_outcomes: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        snap = self.snapshot(t)
        m = len(group_df)
        n_hist = len(self.history_feature_names)
        n_out = len(self.outcome_feature_names)
        hist_mat = np.full((m, n_hist), np.nan, dtype=np.float32)
        out_mat = np.full((m, n_out), np.nan, dtype=np.float32)
        if m == 0:
            return hist_mat, out_mat

        ent_arrays = _extract_entity_arrays(group_df, self.card_key, self.entities)
        amts = group_df[AMOUNT_COL].to_numpy(dtype=np.float64, copy=False)
        t_val = float(t)
        c1h, c24h, c7d = t_val - 3600.0, t_val - 86400.0, t_val - 604800.0

        col_offset = 0
        for prefix, _ in self.entities:
            arr = ent_arrays[prefix]
            act_map = self._act[prefix]
            for i in range(m):
                v = arr[i]
                if not _is_valid_key(v):
                    continue
                k_str = str(v)
                st = act_map.get(k_str)
                if st is None:
                    hist_mat[i, col_offset] = 0.0
                else:
                    cnt, mean, m2, last_t = st
                    hist_mat[i, col_offset] = cnt
                    hist_mat[i, col_offset + 1] = mean
                    if cnt >= 2.0:
                        std = math.sqrt(max(0.0, m2 / (cnt - 1.0)))
                        hist_mat[i, col_offset + 2] = std
                        hist_mat[i, col_offset + 3] = (amts[i] - mean) / max(std, 1e-6)
                    if mean > 0.0:
                        hist_mat[i, col_offset + 4] = amts[i] / mean
                    hist_mat[i, col_offset + 5] = max(0.0, t_val - last_t)
            col_offset += 6

        for prefix in WINDOW_ENTITIES:
            arr = ent_arrays[prefix]
            d1, s1 = self._win_1h[prefix], self._win_sum_1h[prefix]
            d24, s24 = self._win_24h[prefix], self._win_sum_24h[prefix]
            d7, s7 = self._win_7d[prefix], self._win_sum_7d[prefix]
            for i in range(m):
                v = arr[i]
                if not _is_valid_key(v):
                    continue
                k_str = str(v)
                c1, sum1 = self._prune_window(d1, s1, k_str, c1h)
                c24, sum24 = self._prune_window(d24, s24, k_str, c24h)
                c7, sum7 = self._prune_window(d7, s7, k_str, c7d)
                hist_mat[i, col_offset] = c1
                hist_mat[i, col_offset + 1] = sum1
                hist_mat[i, col_offset + 2] = c24
                hist_mat[i, col_offset + 3] = sum24
                hist_mat[i, col_offset + 4] = c7
                hist_mat[i, col_offset + 5] = sum7
            col_offset += 6

        for src_p, _, dname in DIVERSITY_PAIRS:
            arr = ent_arrays[src_p]
            dmap = self._div[dname]
            for i in range(m):
                v = arr[i]
                if not _is_valid_key(v):
                    continue
                s = dmap.get(str(v))
                hist_mat[i, col_offset] = float(len(s)) if s is not None else 0.0
            col_offset += 1

        if include_outcomes:
            prior = snap.prior_rate
            k_smooth = self.smoothing_k
            out_offset = 0
            for prefix, _ in self.entities:
                arr = ent_arrays[prefix]
                rmap = self._resolved[prefix]
                for i in range(m):
                    v = arr[i]
                    if not _is_valid_key(v):
                        continue
                    st = rmap.get(str(v))
                    n_res = st[0] if st is not None else 0.0
                    n_pos = st[1] if st is not None else 0.0
                    out_mat[i, out_offset + 1] = n_res
                    if prior is not None:
                        out_mat[i, out_offset] = (n_pos + k_smooth * prior) / (n_res + k_smooth)
                out_offset += 2

        return hist_mat, out_mat

    def update(
        self,
        events_df: pd.DataFrame,
        *,
        labels: Optional[np.ndarray] = None,
        label_available_at: Optional[np.ndarray] = None,
    ) -> int:
        m = len(events_df)
        if m == 0:
            return 0
        ent_arrays = _extract_entity_arrays(events_df, self.card_key, self.entities)
        times = events_df[TIME_COL].to_numpy(dtype=np.float64, copy=False)
        amts = events_df[AMOUNT_COL].to_numpy(dtype=np.float64, copy=False)
        tx_ids = (
            events_df[ID_COL].to_numpy(copy=False) if ID_COL in events_df.columns else np.arange(m)
        )

        ingested = 0
        for i in range(m):
            tid = tx_ids[i]
            if ID_COL in events_df.columns and tid in self._seen_ids:
                continue
            if ID_COL in events_df.columns:
                self._seen_ids.add(tid)

            t_i = float(times[i])
            a_i = float(amts[i]) if not math.isnan(float(amts[i])) else 0.0
            if t_i > self._last_time:
                self._last_time = t_i
            ingested += 1

            row_pairs: List[Tuple[str, str]] = []
            for prefix, _ in self.entities:
                v = ent_arrays[prefix][i]
                if not _is_valid_key(v):
                    continue
                k_str = str(v)
                row_pairs.append((prefix, k_str))

                act_map = self._act[prefix]
                st = act_map.get(k_str)
                if st is None:
                    act_map[k_str] = [1.0, a_i, 0.0, t_i]
                else:
                    new_cnt = st[0] + 1.0
                    delta = a_i - st[1]
                    new_mean = st[1] + delta / new_cnt
                    delta2 = a_i - new_mean
                    st[0] = new_cnt
                    st[1] = new_mean
                    st[2] += delta * delta2
                    if t_i > st[3]:
                        st[3] = t_i

                if prefix in WINDOW_ENTITIES:
                    for dq_map, sum_map in (
                        (self._win_1h[prefix], self._win_sum_1h[prefix]),
                        (self._win_24h[prefix], self._win_sum_24h[prefix]),
                        (self._win_7d[prefix], self._win_sum_7d[prefix]),
                    ):
                        dq = dq_map.get(k_str)
                        if dq is None:
                            dq = deque()
                            dq_map[k_str] = dq
                        dq.append((t_i, a_i))
                        sum_map[k_str] = sum_map.get(k_str, 0.0) + a_i

            for src_p, dst_p, dname in DIVERSITY_PAIRS:
                sv = ent_arrays[src_p][i]
                dv = ent_arrays[dst_p][i]
                if _is_valid_key(sv) and _is_valid_key(dv):
                    sk, dk = str(sv), str(dv)
                    s = self._div[dname].get(sk)
                    if s is None:
                        self._div[dname][sk] = {dk}
                    else:
                        s.add(dk)

            if labels is not None and label_available_at is not None:
                y_i = float(labels[i])
                avail_i = float(label_available_at[i])
                if not math.isnan(y_i) and math.isfinite(avail_i):
                    self._heap_seq += 1
                    heapq.heappush(
                        self._pending_heap,
                        (avail_i, self._heap_seq, y_i, tuple(row_pairs)),
                    )

        return ingested

    def _featurize_slice(
        self,
        ent_arrays: Dict[str, np.ndarray],
        amts: np.ndarray,
        start: int,
        end: int,
        t_val: float,
        include_outcomes: bool,
        hist_out: np.ndarray,
        out_out: np.ndarray,
    ) -> None:
        snap = self.snapshot(t_val)
        c1h, c24h, c7d = t_val - 3600.0, t_val - 86400.0, t_val - 604800.0
        col_offset = 0
        for prefix, _ in self.entities:
            arr = ent_arrays[prefix]
            act_map = self._act[prefix]
            for i in range(start, end):
                v = arr[i]
                if v is None:
                    continue
                st = act_map.get(v)
                if st is None:
                    hist_out[i, col_offset] = 0.0
                else:
                    cnt, mean, m2, last_t = st
                    hist_out[i, col_offset] = cnt
                    hist_out[i, col_offset + 1] = mean
                    if cnt >= 2.0:
                        std = math.sqrt(max(0.0, m2 / (cnt - 1.0)))
                        hist_out[i, col_offset + 2] = std
                        hist_out[i, col_offset + 3] = (amts[i] - mean) / max(std, 1e-6)
                    if mean > 0.0:
                        hist_out[i, col_offset + 4] = amts[i] / mean
                    hist_out[i, col_offset + 5] = max(0.0, t_val - last_t)
            col_offset += 6

        for prefix in WINDOW_ENTITIES:
            arr = ent_arrays[prefix]
            d1, s1 = self._win_1h[prefix], self._win_sum_1h[prefix]
            d24, s24 = self._win_24h[prefix], self._win_sum_24h[prefix]
            d7, s7 = self._win_7d[prefix], self._win_sum_7d[prefix]
            for i in range(start, end):
                v = arr[i]
                if v is None:
                    continue
                c1, sum1 = self._prune_window(d1, s1, v, c1h)
                c24, sum24 = self._prune_window(d24, s24, v, c24h)
                c7, sum7 = self._prune_window(d7, s7, v, c7d)
                hist_out[i, col_offset] = c1
                hist_out[i, col_offset + 1] = sum1
                hist_out[i, col_offset + 2] = c24
                hist_out[i, col_offset + 3] = sum24
                hist_out[i, col_offset + 4] = c7
                hist_out[i, col_offset + 5] = sum7
            col_offset += 6

        for src_p, _, dname in DIVERSITY_PAIRS:
            arr = ent_arrays[src_p]
            dmap = self._div[dname]
            for i in range(start, end):
                v = arr[i]
                if v is None:
                    continue
                s = dmap.get(v)
                hist_out[i, col_offset] = float(len(s)) if s is not None else 0.0
            col_offset += 1

        if include_outcomes:
            prior = snap.prior_rate
            k_smooth = self.smoothing_k
            out_offset = 0
            for prefix, _ in self.entities:
                arr = ent_arrays[prefix]
                rmap = self._resolved[prefix]
                for i in range(start, end):
                    v = arr[i]
                    if v is None:
                        continue
                    st = rmap.get(v)
                    n_res = st[0] if st is not None else 0.0
                    n_pos = st[1] if st is not None else 0.0
                    out_out[i, out_offset + 1] = n_res
                    if prior is not None:
                        out_out[i, out_offset] = (n_pos + k_smooth * prior) / (n_res + k_smooth)
                out_offset += 2

    def _update_slice(
        self,
        ent_arrays: Dict[str, np.ndarray],
        times: np.ndarray,
        amts: np.ndarray,
        tx_ids: Optional[np.ndarray],
        start: int,
        end: int,
        labels: Optional[np.ndarray],
        label_available_at: Optional[np.ndarray],
    ) -> None:
        for i in range(start, end):
            if tx_ids is not None:
                tid = tx_ids[i]
                if tid in self._seen_ids:
                    continue
                self._seen_ids.add(tid)

            t_i = float(times[i])
            a_i = float(amts[i])
            if math.isnan(a_i):
                a_i = 0.0
            if t_i > self._last_time:
                self._last_time = t_i

            row_pairs: List[Tuple[str, str]] = []
            for prefix, _ in self.entities:
                k_str = ent_arrays[prefix][i]
                if k_str is None:
                    continue
                row_pairs.append((prefix, k_str))
                act_map = self._act[prefix]
                st = act_map.get(k_str)
                if st is None:
                    act_map[k_str] = [1.0, a_i, 0.0, t_i]
                else:
                    new_cnt = st[0] + 1.0
                    delta = a_i - st[1]
                    new_mean = st[1] + delta / new_cnt
                    delta2 = a_i - new_mean
                    st[0] = new_cnt
                    st[1] = new_mean
                    st[2] += delta * delta2
                    if t_i > st[3]:
                        st[3] = t_i

                if prefix in WINDOW_ENTITIES:
                    for dq_map, sum_map in (
                        (self._win_1h[prefix], self._win_sum_1h[prefix]),
                        (self._win_24h[prefix], self._win_sum_24h[prefix]),
                        (self._win_7d[prefix], self._win_sum_7d[prefix]),
                    ):
                        dq = dq_map.get(k_str)
                        if dq is None:
                            dq = deque()
                            dq_map[k_str] = dq
                        dq.append((t_i, a_i))
                        sum_map[k_str] = sum_map.get(k_str, 0.0) + a_i

            for src_p, dst_p, dname in DIVERSITY_PAIRS:
                sk = ent_arrays[src_p][i]
                dk = ent_arrays[dst_p][i]
                if sk is not None and dk is not None:
                    s = self._div[dname].get(sk)
                    if s is None:
                        self._div[dname][sk] = {dk}
                    else:
                        s.add(dk)

            if labels is not None and label_available_at is not None:
                y_i = float(labels[i])
                avail_i = float(label_available_at[i])
                if not math.isnan(y_i) and math.isfinite(avail_i):
                    self._heap_seq += 1
                    heapq.heappush(
                        self._pending_heap,
                        (avail_i, self._heap_seq, y_i, tuple(row_pairs)),
                    )

    def featurize_stream(
        self,
        df: pd.DataFrame,
        *,
        labels: Optional[np.ndarray] = None,
        label_available_at: Optional[np.ndarray] = None,
        include_outcomes: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(df)
        n_hist = len(self.history_feature_names)
        n_out = len(self.outcome_feature_names)
        if n == 0:
            return (
                np.empty((0, n_hist), dtype=np.float32),
                np.empty((0, n_out), dtype=np.float32),
            )
        times = df[TIME_COL].to_numpy(dtype=np.float64, copy=False)
        if n > 1 and np.any(np.diff(times) < 0):
            raise ValueError("df must be sorted non-decreasing by TransactionDT.")

        amts = df[AMOUNT_COL].to_numpy(dtype=np.float64, copy=False)
        tx_ids = df[ID_COL].to_numpy(copy=False) if ID_COL in df.columns else None
        raw_ents = _extract_entity_arrays(df, self.card_key, self.entities)
        # Normalize valid keys to str / None once for fast inner loop
        ent_arrays: Dict[str, np.ndarray] = {}
        for p, arr in raw_ents.items():
            ent_arrays[p] = np.array(
                [str(v) if _is_valid_key(v) else None for v in arr], dtype=object
            )

        hist_out = np.full((n, n_hist), np.nan, dtype=np.float32)
        out_out = np.full((n, n_out), np.nan, dtype=np.float32)

        i = 0
        while i < n:
            t_cur = float(times[i])
            j = i + 1
            while j < n and times[j] == t_cur:
                j += 1
            self._featurize_slice(
                ent_arrays, amts, i, j, t_cur, include_outcomes, hist_out, out_out
            )
            self._update_slice(ent_arrays, times, amts, tx_ids, i, j, labels, label_available_at)
            i = j

        return hist_out, out_out
