"""
Strictly causal event-to-event temporal graph construction and learned causal edge gating
for RBGNNPlus.

Eliminates intra-window look-ahead by construction:
* Every edge runs strictly from an earlier event src to a later event dst with
  t_src < t_dst (same-timestamp events NEVER connect to each other).
* Each event connects from its k most recent strictly earlier events sharing any entity key.
* Per-edge time gaps are edge_dt = t_dst - t_src > 0 (normalised by a training-fixed
  time_scale, never by the evaluation window's max timestamp).
* A rolling CausalGraphHistory carries the k most recent prior events per entity across
  window boundaries so window borders do not cut off an account's past.
* LearnedCausalGate replaces the hand-designed exponential decay filter with an end-to-end
  neural module that scores every causal neighbor edge for causal plausibility from strictly
  past-only timing, arrival-order/rank, direction/asymmetry, and endpoint context features.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Literal, Optional, Sequence, Tuple, overload

import numpy as np
import torch
import torch.nn as nn

CausalMode = Literal["none", "static", "learned"]
CAUSAL_EDGE_FEATURE_DIM = 13


@dataclass
class CausalGraphHistory:
    """Rolling per-entity buffer of the k most recent strictly earlier events."""

    k_recent: int = 5
    entity_events: Dict[Tuple[int, str], Deque[Tuple[float, int]]] = field(default_factory=dict)
    features_list: List[np.ndarray] = field(default_factory=list)
    times_list: List[float] = field(default_factory=list)

    def reset(self) -> None:
        self.entity_events.clear()
        self.features_list.clear()
        self.times_list.clear()


@overload
def build_causal_event_graph(
    x_events: np.ndarray,
    times: np.ndarray,
    entity_columns: Sequence[np.ndarray],
    *,
    k_recent: int = 5,
    history: Optional[CausalGraphHistory] = None,
    return_edge_dir: Literal[False] = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]: ...


@overload
def build_causal_event_graph(
    x_events: np.ndarray,
    times: np.ndarray,
    entity_columns: Sequence[np.ndarray],
    *,
    k_recent: int = 5,
    history: Optional[CausalGraphHistory] = None,
    return_edge_dir: Literal[True],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]: ...


def build_causal_event_graph(
    x_events: np.ndarray,
    times: np.ndarray,
    entity_columns: Sequence[np.ndarray],
    *,
    k_recent: int = 5,
    history: Optional[CausalGraphHistory] = None,
    return_edge_dir: bool = False,
) -> (
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
    | Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor]
):
    """
    Build a strictly causal directed event-to-event graph for a chronological window.

    Returns ``(x_all [N_ctx + N, F], edge_index [2, E], edge_dt [E], n_ctx)`` (or appends
    ``edge_dir [E]`` in ``[-1, +1]`` when ``return_edge_dir=True``), where the current
    window's N events occupy indices ``n_ctx .. n_ctx + N - 1``. Every edge ``u -> v``
    satisfies ``t[u] < t[v]`` and ``edge_dt = t[v] - t[u] > 0``.
    """
    n = len(x_events)
    if n == 0:
        f_dim = x_events.shape[1] if x_events.ndim == 2 else 0
        empty_x = torch.zeros((0, f_dim), dtype=torch.float32)
        empty_ei = torch.zeros((2, 0), dtype=torch.long)
        empty_dt = torch.zeros((0,), dtype=torch.float32)
        if return_edge_dir:
            return empty_x, empty_ei, empty_dt, 0, torch.zeros((0,), dtype=torch.float32)
        return empty_x, empty_ei, empty_dt, 0

    times_f64 = np.asarray(times, dtype=np.float64)
    if n > 1 and np.any(np.diff(times_f64) < -1e-9):
        raise ValueError("Events must be sorted non-decreasing by timestamp.")

    ctx_global_to_local: Dict[int, int] = {}
    ctx_features: List[np.ndarray] = []

    def _get_ctx_local(global_pos: int) -> int:
        loc = ctx_global_to_local.get(global_pos)
        if loc is None:
            loc = len(ctx_features)
            ctx_global_to_local[global_pos] = loc
            assert history is not None
            ctx_features.append(history.features_list[global_pos])
        return loc

    num_cols = max(1, len(entity_columns))

    def _col_dir(c_idx: int) -> float:
        if num_cols == 1:
            return 1.0
        return 1.0 - 2.0 * (float(c_idx) / float(num_cols - 1))

    win_entity_events: Dict[Tuple[int, str], Deque[Tuple[float, int]]] = {}
    raw_edges: List[Tuple[bool, int, int, float, float]] = []

    i = 0
    while i < n:
        t_cur = float(times_f64[i])
        j = i + 1
        while j < n and times_f64[j] == t_cur:
            j += 1

        # 1. Query strictly earlier events for every row in [i, j)
        for row in range(i, j):
            seen_src: set[Tuple[bool, int]] = set()
            for c_idx, col in enumerate(entity_columns):
                val = col[row]
                if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
                    continue
                key = (c_idx, str(val))
                candidates: List[Tuple[float, bool, int]] = []
                w_dq = win_entity_events.get(key)
                if w_dq:
                    for t_prev, w_idx in w_dq:
                        if t_prev < t_cur:
                            candidates.append((t_prev, False, w_idx))
                if history is not None and len(candidates) < k_recent:
                    h_dq = history.entity_events.get(key)
                    if h_dq:
                        for t_prev, g_idx in h_dq:
                            if t_prev < t_cur:
                                candidates.append((t_prev, True, g_idx))
                if not candidates:
                    continue
                if len(candidates) > k_recent:
                    candidates.sort(key=lambda item: item[0], reverse=True)
                    candidates = candidates[:k_recent]
                d_val = _col_dir(c_idx)
                for t_prev, is_ctx, idx in candidates:
                    if is_ctx:
                        loc = _get_ctx_local(idx)
                        sig = (True, loc)
                        if sig not in seen_src:
                            seen_src.add(sig)
                            raw_edges.append((True, loc, row, t_cur - t_prev, d_val))
                    else:
                        sig = (False, idx)
                        if sig not in seen_src:
                            seen_src.add(sig)
                            raw_edges.append((False, idx, row, t_cur - t_prev, d_val))

        # 2. Update window and history AFTER scoring the entire equal-timestamp group
        for row in range(i, j):
            g_pos = -1
            if history is not None:
                g_pos = len(history.features_list)
                history.features_list.append(x_events[row].copy())
                history.times_list.append(t_cur)
            for c_idx, col in enumerate(entity_columns):
                val = col[row]
                if val is None or val == "" or (isinstance(val, float) and np.isnan(val)):
                    continue
                key = (c_idx, str(val))
                w_dq = win_entity_events.get(key)
                if w_dq is None:
                    w_dq = deque(maxlen=k_recent)
                    win_entity_events[key] = w_dq
                w_dq.append((t_cur, row))
                if history is not None:
                    h_dq = history.entity_events.get(key)
                    if h_dq is None:
                        h_dq = deque(maxlen=k_recent)
                        history.entity_events[key] = h_dq
                    h_dq.append((t_cur, g_pos))
        i = j

    n_ctx = len(ctx_features)
    if n_ctx > 0:
        x_all = np.concatenate([np.stack(ctx_features, axis=0), x_events], axis=0).astype(
            np.float32, copy=False
        )
    else:
        x_all = np.asarray(x_events, dtype=np.float32)

    if raw_edges:
        src_arr = np.fromiter(
            (idx if is_ctx else (n_ctx + idx) for is_ctx, idx, _, _, _ in raw_edges),
            dtype=np.int64,
            count=len(raw_edges),
        )
        dst_arr = np.fromiter(
            (n_ctx + dst for _, _, dst, _, _ in raw_edges),
            dtype=np.int64,
            count=len(raw_edges),
        )
        dt_arr = np.fromiter(
            (dt for _, _, _, dt, _ in raw_edges),
            dtype=np.float32,
            count=len(raw_edges),
        )
        dir_arr = np.fromiter(
            (d_val for _, _, _, _, d_val in raw_edges),
            dtype=np.float32,
            count=len(raw_edges),
        )
        edge_index = torch.from_numpy(np.stack([src_arr, dst_arr], axis=0))
        edge_dt = torch.from_numpy(dt_arr)
        edge_dir = torch.from_numpy(dir_arr)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_dt = torch.zeros((0,), dtype=torch.float32)
        edge_dir = torch.zeros((0,), dtype=torch.float32)

    if return_edge_dir:
        return torch.from_numpy(x_all), edge_index, edge_dt, n_ctx, edge_dir
    return torch.from_numpy(x_all), edge_index, edge_dt, n_ctx


def compute_causal_edge_features(
    edge_index: torch.Tensor,
    dt: torch.Tensor,
    num_nodes: int,
    edge_dir: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Compute strictly past-only edge-causality features ``[E, 13]`` for ``LearnedCausalGate``.

    Every feature for edge ``e = (u -> v)`` depends ONLY on ``v``'s incoming past edges
    (all satisfying ``t_src < t_v``) and ``u``'s incoming past edges (all satisfying
    ``t < t_u < t_v``), guaranteeing zero future look-ahead:

    1. **Timing (6)**: ``dt``, ``log1p(dt)``, ``1 / (1 + dt)``, ``exp(-dt)``,
       ``exp(-10 * dt)``, ``log1p(gap_to_more_recent_in_edge)``.
    2. **Order / Rank (4)**: normalized arrival rank among ``v``'s incoming past edges
       (``0`` = most recent, ``1`` = oldest), reciprocal rank ``1 / (1 + rank)``,
       ``log1p(deg_in(v))``, ``log1p(deg_in(u))``.
    3. **Direction & Structural Asymmetry (3)**: explicit ``edge_dir`` in ``[-1, +1]``,
       past-only degree asymmetry ``log1p(deg_in(v)) - log1p(deg_in(u))``, and
       ``is_most_recent`` indicator (``rank == 0``).
    """
    num_edges = int(edge_index.size(1))
    device = dt.device
    if num_edges == 0:
        return torch.zeros((0, CAUSAL_EDGE_FEATURE_DIM), dtype=torch.float32, device=device)

    src, dst = edge_index[0], edge_index[1]
    dt_pos = dt.to(torch.float32).clamp(min=0.0)

    # Strictly causal in-degrees: all incoming edges of v have t < t_v,
    # and all incoming edges of u have t < t_u < t_v.
    deg_in = torch.bincount(dst, minlength=num_nodes).to(torch.float32)
    deg_v = deg_in[dst]
    deg_u = deg_in[src]
    log_deg_v = torch.log1p(deg_v)
    log_deg_u = torch.log1p(deg_u)

    # Vectorized per-destination recency rank (0 = smallest dt / most recent)
    # and gap to immediately more recent incoming edge of the same destination.
    p1 = torch.argsort(dt_pos, stable=True)
    p2 = torch.argsort(dst[p1], stable=True)
    perm = p1[p2]

    dst_s = dst[perm]
    dt_s = dt_pos[perm]
    is_new = torch.ones(num_edges, dtype=torch.bool, device=device)
    if num_edges > 1:
        is_new[1:] = dst_s[1:] != dst_s[:-1]

    idx = torch.arange(num_edges, device=device)
    group_starts = torch.where(is_new, idx, torch.zeros_like(idx))
    group_starts = torch.cummax(group_starts, dim=0).values
    rank_s = (idx - group_starts).to(torch.float32)

    gap_s = torch.zeros_like(dt_s)
    if num_edges > 1:
        gap_s[1:] = (dt_s[1:] - dt_s[:-1]).clamp(min=0.0)
        gap_s[is_new] = 0.0

    rank = torch.empty_like(rank_s)
    rank[perm] = rank_s
    gap = torch.empty_like(gap_s)
    gap[perm] = gap_s

    norm_rank = rank / (deg_v - 1.0).clamp(min=1.0)
    recip_rank = 1.0 / (1.0 + rank)
    is_most_recent = (rank == 0.0).to(torch.float32)

    if edge_dir is None:
        dir_feat = torch.ones(num_edges, dtype=torch.float32, device=device)
    else:
        dir_feat = edge_dir.to(device=device, dtype=torch.float32)

    feats = torch.stack(
        [
            dt_pos.clamp(max=1e4),
            torch.log1p(dt_pos),
            1.0 / (1.0 + dt_pos),
            torch.exp(-dt_pos.clamp(max=50.0)),
            torch.exp((-10.0 * dt_pos).clamp(min=-50.0)),
            torch.log1p(gap),
            norm_rank,
            recip_rank,
            log_deg_v,
            log_deg_u,
            dir_feat,
            log_deg_v - log_deg_u,
            is_most_recent,
        ],
        dim=-1,
    )
    return feats


class LearnedCausalGate(nn.Module):
    """
    End-to-end learned causal edge-gating module for RBGNNPlus.

    Replaces the static exponential decay filter with a lightweight neural gate
    ``g_e in (0, 1)`` that scores each causal neighbor edge ``u -> v`` for causal
    plausibility using strictly past-only timing, arrival order/rank, direction/asymmetry,
    and endpoint node representations ``(h_src, h_dst, |h_dst - h_src|)``.
    """

    def __init__(self, dim: int, gate_hidden: int = 16, dropout: float = 0.0):
        super().__init__()
        self.dim = dim
        self.gate_hidden = gate_hidden
        self.feat_proj = nn.Linear(CAUSAL_EDGE_FEATURE_DIM, gate_hidden)
        self.src_proj = nn.Linear(dim, gate_hidden, bias=False)
        self.dst_proj = nn.Linear(dim, gate_hidden, bias=False)
        self.diff_scale = nn.Parameter(torch.ones(gate_hidden))
        self.norm = nn.LayerNorm(gate_hidden)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(gate_hidden, 1)
        # Learnable positive temperature initialised near 1.0 for smooth gradients.
        self.raw_temp = nn.Parameter(torch.tensor(0.5413248546))  # softplus ~= 1.0

    def forward(
        self,
        h_src: torch.Tensor,
        h_dst: torch.Tensor,
        edge_index: torch.Tensor,
        dt: torch.Tensor,
        num_nodes: int,
        edge_dir: Optional[torch.Tensor] = None,
        edge_feats: Optional[torch.Tensor] = None,
        h_nodes: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return causal plausibility gate weights ``g_e in (0, 1)`` of shape ``[E]``."""
        if edge_index.size(1) == 0:
            return dt.new_zeros((0,))
        if edge_feats is None:
            edge_feats = compute_causal_edge_features(edge_index, dt, num_nodes, edge_dir=edge_dir)
        if h_nodes is not None:
            src, dst = edge_index[0], edge_index[1]
            ps = self.src_proj(h_nodes)[src]
            pd = self.dst_proj(h_nodes)[dst]
        else:
            ps = self.src_proj(h_src)
            pd = self.dst_proj(h_dst)
        combined = self.feat_proj(edge_feats) + ps + pd + torch.abs(pd - ps) * self.diff_scale
        logits = self.out_proj(self.drop(self.act(self.norm(combined)))).squeeze(-1)
        temp = torch.nn.functional.softplus(self.raw_temp).clamp(min=0.1)
        return torch.sigmoid(logits / temp)


def split_after_ties(clock: Sequence[float] | np.ndarray, fraction: float) -> int:
    """Split a non-decreasing timestamp sequence strictly after any tied-timestamp block."""
    t = np.asarray(clock, dtype=np.float64)
    if len(t) < 2 or not 0.0 < fraction < 1.0 or np.any(np.diff(t) < 0):
        raise ValueError("Need chronological training blocks with 0 < fraction < 1.")
    target_idx = max(0, int(len(t) * fraction) - 1)
    j = int(np.searchsorted(t, t[target_idx], side="right"))
    if j >= len(t):
        boundaries = np.flatnonzero(np.diff(t) > 0) + 1
        if len(boundaries) == 0:
            raise ValueError("No strictly later stacking rows (all timestamps tied).")
        j = int(boundaries[-1])
    return j
