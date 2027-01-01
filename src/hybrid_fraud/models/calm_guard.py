"""Label-free smooth calm-period guard and K=20 temporal GRU wave model.

During calm traffic the guard falls back to the quieter tabular / causal-feature
LightGBM score; when a strictly causal rolling wave signal rises above normal
validation levels, it smoothly ramps weight onto the temporal GRU-boosted model.

Causality guarantee:
    At transaction index t, the wave signal uses ONLY transactions with index
    strictly < t ([max(0, t - window_size), t)). All score-standardization
    parameters and wave thresholds are fit strictly on validation data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.utils import softmax as segment_softmax

from .rbgnn_plus import RBGNNPlus


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def causal_rolling_mean(x: np.ndarray, window_size: int) -> np.ndarray:
    """Rolling mean of x[max(0, t - window_size) : t] for each index t.

    Uses nothing at or after t; returns 0.0 at t = 0.
    """
    if window_size < 1:
        raise ValueError("window_size must be >= 1.")
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1-D array, got shape {arr.shape}.")
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, out=cs[1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - window_size)
    cnt = np.maximum(1, idx - lo)
    out = (cs[idx] - cs[lo]) / cnt
    out[0] = 0.0
    return out


@dataclass
class CalmGuardConfig:
    """Configuration for the label-free smooth calm-period guard (smooth_lf_k20).

    Defaults are the validation-tuned smooth_lf_k20 settings from S-FFSD:
    gru_history_k=20, window_size=200, wave_quantile_lo=0.85, wave_quantile_hi=0.98.
    """

    enabled: bool = True
    gru_history_k: int = 20
    window_size: int = 200
    val_score_quantile: float = 0.95
    wave_quantile_lo: float = 0.85
    wave_quantile_hi: float = 0.98
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.gru_history_k < 1:
            raise ValueError("gru_history_k must be >= 1.")
        if self.window_size < 1:
            raise ValueError("window_size must be >= 1.")
        if not (0.0 < self.val_score_quantile < 1.0):
            raise ValueError("val_score_quantile must lie strictly in (0, 1).")
        if not (0.0 <= self.wave_quantile_lo < self.wave_quantile_hi <= 1.0):
            raise ValueError("Require 0 <= wave_quantile_lo < wave_quantile_hi <= 1.")
        if not (0.0 < self.eps < 0.5):
            raise ValueError("eps must lie strictly in (0, 0.5).")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CalmGuardConfig:
        valid = {
            "enabled",
            "gru_history_k",
            "window_size",
            "val_score_quantile",
            "wave_quantile_lo",
            "wave_quantile_hi",
            "eps",
        }
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


class CalmPeriodGuard:
    """Strictly causal label-free smooth calm-period guard.

    Blends validation-standardized LightGBM (calm fallback) and temporal GRU (wave)
    scores using a smooth ramp driven by the rolling fraction of past transactions
    flagged above the GRU validation alert threshold:

        w(t) = clip((sig(t) - tau_lo) / (tau_hi - tau_lo), 0, 1)
        s_gated(t) = (1 - w(t)) * s_lgbm(t) + w(t) * s_gru(t)

    where sig(t) is computed strictly over [max(0, t - window_size), t).
    """

    def __init__(self, config: Optional[CalmGuardConfig] = None) -> None:
        self.config = config if config is not None else CalmGuardConfig()
        self._fitted: bool = False
        self.lgbm_mu: float = 0.0
        self.lgbm_sd: float = 1.0
        self.lgbm_q_anchor: float = 0.0
        self.gru_mu: float = 0.0
        self.gru_sd: float = 1.0
        self.gru_q_anchor: float = 0.0
        self.gru_prob_threshold: float = 0.5
        self.tau_lo: float = 0.05
        self.tau_hi: float = 0.25

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("CalmPeriodGuard must be fitted on validation scores first.")

    def fit(
        self,
        p_lgbm_val: np.ndarray,
        p_gru_val: np.ndarray,
        *,
        val_labeled_mask: Optional[np.ndarray] = None,
    ) -> CalmPeriodGuard:
        """Fit score standardization and wave ramp thresholds strictly on validation."""
        pl = np.asarray(p_lgbm_val, dtype=np.float64)
        pg = np.asarray(p_gru_val, dtype=np.float64)
        if pl.ndim != 1 or pg.ndim != 1 or len(pl) != len(pg):
            raise ValueError("p_lgbm_val and p_gru_val must be 1-D arrays of equal length.")
        if len(pl) < 2:
            raise ValueError("Validation arrays must contain at least 2 entries.")

        if val_labeled_mask is None:
            mask = np.ones(len(pl), dtype=bool)
        else:
            mask = np.asarray(val_labeled_mask, dtype=bool)
            if mask.shape != pl.shape or not bool(mask.any()):
                raise ValueError("val_labeled_mask must match shape and have at least one True.")

        q = self.config.val_score_quantile
        zl = _logit(pl[mask], self.config.eps)
        self.lgbm_mu = float(zl.mean())
        self.lgbm_sd = float(zl.std())
        if self.lgbm_sd < 1e-9:
            self.lgbm_sd = 1.0
        self.lgbm_q_anchor = float(np.quantile((zl - self.lgbm_mu) / self.lgbm_sd, q))

        zg = _logit(pg[mask], self.config.eps)
        self.gru_mu = float(zg.mean())
        self.gru_sd = float(zg.std())
        if self.gru_sd < 1e-9:
            self.gru_sd = 1.0
        self.gru_q_anchor = float(np.quantile((zg - self.gru_mu) / self.gru_sd, q))
        self.gru_prob_threshold = float(np.quantile(pg[mask], q))

        sig_val = causal_rolling_mean(
            (pg >= self.gru_prob_threshold).astype(np.float64), self.config.window_size
        )
        self.tau_lo = float(np.quantile(sig_val, self.config.wave_quantile_lo))
        self.tau_hi = float(np.quantile(sig_val, self.config.wave_quantile_hi))
        if self.tau_hi <= self.tau_lo + 1e-9:
            self.tau_hi = self.tau_lo + 0.05

        self._fitted = True
        return self

    def standardize_lgbm(self, p_lgbm: np.ndarray) -> np.ndarray:
        self._require_fitted()
        z = _logit(p_lgbm, self.config.eps)
        return (z - self.lgbm_mu) / self.lgbm_sd - self.lgbm_q_anchor

    def standardize_gru(self, p_gru: np.ndarray) -> np.ndarray:
        self._require_fitted()
        z = _logit(p_gru, self.config.eps)
        return (z - self.gru_mu) / self.gru_sd - self.gru_q_anchor

    def compute_wave_signal(self, p_gru: np.ndarray) -> np.ndarray:
        """Strictly causal rolling share of past GRU high-risk flags in [t - W, t)."""
        self._require_fitted()
        pg = np.asarray(p_gru, dtype=np.float64)
        hi = (pg >= self.gru_prob_threshold).astype(np.float64)
        return causal_rolling_mean(hi, self.config.window_size)

    def compute_gate_weights(self, p_gru: np.ndarray) -> np.ndarray:
        """Smooth blend weights w(t) in [0, 1] (0 = LightGBM, 1 = GRU)."""
        self._require_fitted()
        pg = np.asarray(p_gru, dtype=np.float64)
        if not self.config.enabled:
            return np.zeros(len(pg), dtype=np.float64)
        sig = self.compute_wave_signal(pg)
        denom = max(1e-9, self.tau_hi - self.tau_lo)
        return np.clip((sig - self.tau_lo) / denom, 0.0, 1.0)

    def score(
        self,
        p_lgbm: np.ndarray,
        p_gru: np.ndarray,
        *,
        return_details: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Compute calm-period guarded scores for a chronological sequence of transactions."""
        self._require_fitted()
        pl = np.asarray(p_lgbm, dtype=np.float64)
        pg = np.asarray(p_gru, dtype=np.float64)
        if pl.ndim != 1 or pg.ndim != 1 or len(pl) != len(pg):
            raise ValueError("p_lgbm and p_gru must be 1-D arrays of equal length.")

        s_lgbm = self.standardize_lgbm(pl)
        s_gru = self.standardize_gru(pg)
        sig = self.compute_wave_signal(pg)
        if not self.config.enabled:
            w = np.zeros(len(pg), dtype=np.float64)
        else:
            denom = max(1e-9, self.tau_hi - self.tau_lo)
            w = np.clip((sig - self.tau_lo) / denom, 0.0, 1.0)
        s_gated = (1.0 - w) * s_lgbm + w * s_gru
        if return_details:
            return s_gated, w, sig
        return s_gated

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "fitted": self._fitted,
            "lgbm_mu": self.lgbm_mu,
            "lgbm_sd": self.lgbm_sd,
            "lgbm_q_anchor": self.lgbm_q_anchor,
            "gru_mu": self.gru_mu,
            "gru_sd": self.gru_sd,
            "gru_q_anchor": self.gru_q_anchor,
            "gru_prob_threshold": self.gru_prob_threshold,
            "tau_lo": self.tau_lo,
            "tau_hi": self.tau_hi,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CalmPeriodGuard:
        cfg = CalmGuardConfig.from_dict(data.get("config") or {})
        guard = cls(cfg)
        guard._fitted = bool(data.get("fitted", False))
        for attr in (
            "lgbm_mu",
            "lgbm_sd",
            "lgbm_q_anchor",
            "gru_mu",
            "gru_sd",
            "gru_q_anchor",
            "gru_prob_threshold",
            "tau_lo",
            "tau_hi",
        ):
            if attr in data:
                setattr(guard, attr, float(data[attr]))
        return guard


class TemporalGRUGNN(nn.Module):
    """Temporal GRU wave model over RBGNNPlus with configurable history k_recent.

    Defaults to k_recent=20 (the K=20 history length validated on S-FFSD).
    Incoming causal edges per destination node are trimmed to the k_recent most
    recent past interactions (smallest dt), aggregated with exponential recency
    weights, and folded into the RBGNNPlus node embedding via a GRUCell.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        out_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.0,
        k_recent: int = 20,
        bidirectional: bool = False,
        init_lambda: float = 1.0,
    ) -> None:
        super().__init__()
        if k_recent < 1:
            raise ValueError("k_recent must be >= 1.")
        self.k_recent = k_recent
        self.hidden_dim = hidden_dim
        self.gnn = RBGNNPlus(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            dropout=dropout,
            use_memory=False,
            bidirectional=bidirectional,
            init_lambda=init_lambda,
        )
        self.hist_proj = nn.Linear(hidden_dim, hidden_dim)
        self.gru_cell = nn.GRUCell(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    @staticmethod
    def _trim_k_recent(
        edge_index: torch.Tensor, dt: torch.Tensor, k_recent: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Keep at most the k_recent most recent (smallest dt) incoming edges per dst."""
        num_edges = edge_index.size(1)
        if num_edges == 0:
            return edge_index, dt
        dst = edge_index[1]
        order = torch.argsort(dt, stable=True)
        order = order[torch.argsort(dst[order], stable=True)]
        dst_sorted = dst[order]
        keep_mask = torch.zeros(num_edges, dtype=torch.bool, device=edge_index.device)
        is_new = torch.ones(num_edges, dtype=torch.bool, device=edge_index.device)
        if num_edges > 1:
            is_new[1:] = dst_sorted[1:] != dst_sorted[:-1]
        group_starts = torch.nonzero(is_new, as_tuple=False).squeeze(-1)
        group_ends = torch.cat(
            [group_starts[1:], torch.tensor([num_edges], device=edge_index.device)]
        )
        for s, e in zip(group_starts.tolist(), group_ends.tolist(), strict=True):
            keep_mask[s : min(e, s + k_recent)] = True
        kept = order[keep_mask]
        return edge_index[:, kept], dt[kept]

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_time: torch.Tensor,
        query_time: Optional[float] = None,
        time_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Return GRU-updated node embeddings [N, hidden_dim]."""
        h_self0 = self.gnn.input_proj(x)
        ei, dt = self.gnn.prepare_edges(edge_index, edge_time, query_time, time_scale)
        ei, dt = self._trim_k_recent(ei, dt, self.k_recent)

        h = h_self0
        for layer in self.gnn.layers:
            h = layer(h, ei, dt)

        if ei.size(1) > 0:
            src, dst = ei[0], ei[1]
            w_rec = torch.exp(-dt.clamp(min=0.0))
            w_norm = segment_softmax(torch.log(w_rec.clamp(min=1e-6)), dst, num_nodes=h.size(0))
            msg = self.hist_proj(h_self0[src]) * w_norm.unsqueeze(-1)
            agg = torch.zeros_like(h).index_add(0, dst, msg)
        else:
            agg = torch.zeros_like(h)

        return self.norm(self.gru_cell(agg, h))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_time: torch.Tensor,
        query_time: Optional[float] = None,
        time_scale: Optional[float] = None,
    ) -> torch.Tensor:
        """Class logits [N, out_dim]."""
        return self.classifier(self.encode(x, edge_index, edge_time, query_time, time_scale))
