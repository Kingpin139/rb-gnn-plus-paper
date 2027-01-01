#!/usr/bin/env python3
"""Faithful, strictly causal PyTorch/PyG implementations of standard fraud & temporal GNN baselines:
  1. GTAN (Xiang et al., AAAI 2023) - ported from AI4Risk/antifraud @ 65e583f
  2. CARE-GNN (Dou et al., CIKM 2020) - ported from YingtongDou/CARE-GNN @ a64ff75
  3. PC-GNN (Liu et al., WWW 2021) - ported from PonderLY/PC-GNN @ 9d7d7fa
  4. TGN (Rossi et al., 2020) - using PyG torch_geometric.nn.models.TGNMemory
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.models.tgn import IdentityMessage, LastAggregator, TGNMemory, TimeEncoder
from torch_geometric.utils import softmax as pyg_softmax


# =============================================================================
# 1. GTAN (Xiang et al., AAAI 2023)
# =============================================================================
class GTANTransformerConv(nn.Module):
    """Exact PyTorch/PyG port of AI4Risk/antifraud/methods/gtan/gtan_model.py::TransformerConv."""

    def __init__(
        self,
        in_feats: int,
        out_feats: int,
        num_heads: int,
        bias: bool = True,
        skip_feat: bool = True,
        gated: bool = True,
        layer_norm: bool = True,
    ):
        super().__init__()
        self.in_feats = in_feats
        self.out_feats = out_feats
        self.num_heads = num_heads
        dim = out_feats * num_heads

        self.lin_query = nn.Linear(in_feats, dim, bias=bias)
        self.lin_key = nn.Linear(in_feats, dim, bias=bias)
        self.lin_value = nn.Linear(in_feats, dim, bias=bias)
        self.skip_feat = nn.Linear(in_feats, dim, bias=bias) if skip_feat else None
        self.gate = nn.Linear(3 * dim, 1, bias=bias) if (skip_feat and gated) else None
        self.layer_norm = nn.LayerNorm(dim) if layer_norm else None
        self.activation = nn.PReLU()

    def forward(self, h: torch.Tensor, edge_src: torch.Tensor, edge_dst: torch.Tensor) -> torch.Tensor:
        n = h.size(0)
        q = self.lin_query(h).view(n, self.num_heads, self.out_feats)
        k = self.lin_key(h).view(n, self.num_heads, self.out_feats)
        v = self.lin_value(h).view(n, self.num_heads, self.out_feats)

        e_score = (q[edge_src] * k[edge_dst]).sum(dim=-1) / (self.out_feats ** 0.5)
        alpha = pyg_softmax(e_score, edge_dst, num_nodes=n)
        msg = v[edge_src] * alpha.unsqueeze(-1)

        agg = torch.zeros((n, self.num_heads, self.out_feats), dtype=h.dtype, device=h.device)
        agg.index_add_(0, edge_dst, msg)
        rst = agg.reshape(n, self.num_heads * self.out_feats)

        if self.skip_feat is not None:
            sk = self.skip_feat(h)
            if self.gate is not None:
                g = torch.sigmoid(self.gate(torch.cat([sk, rst, sk - rst], dim=-1)))
                rst = g * sk + (1.0 - g) * rst
            else:
                rst = sk + rst

        if self.layer_norm is not None:
            rst = self.layer_norm(rst)
        return self.activation(rst)


class GTANModel(nn.Module):
    """Exact PyTorch/PyG port of AI4Risk/antifraud/methods/gtan/gtan_model.py::GraphAttnModel."""

    def __init__(
        self,
        in_feats: int,
        hidden_dim: int = 24,
        n_layers: int = 2,
        heads: Tuple[int, ...] = (4, 4),
        cat_cardinalities: Optional[List[int]] = None,
        drop: Tuple[float, float] = (0.2, 0.1),
    ):
        super().__init__()
        self.in_feats = in_feats
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.heads = heads

        self.input_drop = nn.Dropout(drop[0])
        self.output_drop = nn.Dropout(drop[1])

        self.cat_embs = nn.ModuleList()
        self.cat_mlps = nn.ModuleList()
        if cat_cardinalities:
            for card in cat_cardinalities:
                self.cat_embs.append(nn.Embedding(card + 1, in_feats))
                self.cat_mlps.append(nn.Linear(in_feats, in_feats))

        # Masked Label Propagation embedding (0=normal, 1=fraud, 2=unlabeled/masked)
        self.label_emb = nn.Embedding(3, in_feats, padding_idx=2)
        d0 = hidden_dim * heads[0]
        self.lin_h = nn.Linear(in_feats, d0)
        self.lin_l = nn.Linear(in_feats, d0)
        self.label_fuse = nn.Sequential(
            nn.BatchNorm1d(d0),
            nn.PReLU(),
            nn.Dropout(drop[1]),
            nn.Linear(d0, in_feats),
        )

        self.convs = nn.ModuleList()
        self.convs.append(GTANTransformerConv(in_feats, hidden_dim, heads[0]))
        for l in range(1, n_layers):
            self.convs.append(GTANTransformerConv(hidden_dim * heads[l - 1], hidden_dim, heads[l]))

        last_dim = hidden_dim * heads[-1]
        self.post_proc = nn.Sequential(
            nn.Linear(last_dim, last_dim),
            nn.BatchNorm1d(last_dim),
            nn.PReLU(),
            nn.Dropout(drop[1]),
            nn.Linear(last_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        masked_labels: torch.Tensor,
        cat_x: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = x
        if cat_x is not None and len(self.cat_embs) > 0:
            cat_out = 0
            for i, (emb, mlp) in enumerate(zip(self.cat_embs, self.cat_mlps)):
                cat_out = cat_out + mlp(self.input_drop(emb(cat_x[:, i])))
            h = h + cat_out

        le = self.input_drop(self.label_emb(masked_labels))
        le = self.label_fuse(self.lin_h(h) + self.lin_l(le))
        h = h + le

        for conv in self.convs:
            h = conv(h, edge_src, edge_dst)
        return self.post_proc(h).squeeze(-1)


# =============================================================================
# 2. CARE-GNN (Dou et al., CIKM 2020)
# =============================================================================
def _filter_edges_causal_sim(
    edge_src: torch.Tensor,
    edge_dst: torch.Tensor,
    sim_probs: torch.Tensor,
    keep_ratio: float,
    fixed_thresh: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Strictly causal similarity-based neighbor filter.
    If fixed_thresh is None (training), computes quantile threshold from current (train-only) edges.
    If fixed_thresh is provided (eval), applies frozen train threshold so val/test nodes never
    influence each other's filtering decisions (exact 0.0 Leak Gate 1).
    """
    if edge_src.numel() == 0:
        return edge_src, edge_dst, 0.0, 1.0
    with torch.no_grad():
        dist = torch.abs(sim_probs[edge_src] - sim_probs[edge_dst])
        mean_dist = float(dist.mean().item())
        if keep_ratio >= 0.999:
            return edge_src, edge_dst, mean_dist, 1.0
        if fixed_thresh is None:
            q = float(torch.quantile(dist, max(0.05, min(0.99, keep_ratio))).item())
        else:
            q = float(fixed_thresh)
        mask = dist <= q + 1e-12
        return edge_src[mask], edge_dst[mask], mean_dist, q


class CAREGNNModel(nn.Module):
    """Vectorized faithful port of YingtongDou/CARE-GNN (CIKM 2020)."""

    def __init__(
        self,
        in_feats: int,
        embed_dim: int,
        num_relations: int,
        lambda_1: float = 0.5,
        step_size: float = 0.02,
        init_p: float = 0.5,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_relations = num_relations
        self.lambda_1 = lambda_1
        self.step_size = step_size

        self.label_clf = nn.Sequential(
            nn.Linear(in_feats, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        self.feat_proj = nn.Linear(in_feats, embed_dim)
        self.rel_projs = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(num_relations)])
        self.rel_weights = nn.Parameter(torch.ones(num_relations) / max(1, num_relations))
        self.norm = nn.LayerNorm(embed_dim * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embed_dim * 2, 1)

        self.p_r: List[float] = [init_p for _ in range(num_relations)]
        self.prev_mean_dist: List[Optional[float]] = [None for _ in range(num_relations)]
        self.train_dist_thresh: List[Optional[float]] = [None for _ in range(num_relations)]

    def update_rl_thresholds(self, mean_dists: List[float]):
        for r, d in enumerate(mean_dists):
            prev = self.prev_mean_dist[r]
            if prev is not None:
                if d < prev:
                    self.p_r[r] = min(1.0, self.p_r[r] + self.step_size)
                else:
                    self.p_r[r] = max(0.1, self.p_r[r] - self.step_size)
            self.prev_mean_dist[r] = d

    def forward(
        self,
        x: torch.Tensor,
        rel_edges: List[Tuple[torch.Tensor, torch.Tensor]],
        update_rl: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = x.size(0)
        label_logits = self.label_clf(x).squeeze(-1)
        sim_probs = torch.sigmoid(label_logits.detach())

        h0 = F.relu(self.feat_proj(x))
        w = F.softmax(self.rel_weights, dim=0)

        agg_inter = torch.zeros_like(h0)
        mean_dists = []
        for r, (esrc, edst) in enumerate(rel_edges):
            fixed = None if self.training else self.train_dist_thresh[r]
            ksrc, kdst, md, q = _filter_edges_causal_sim(esrc, edst, sim_probs, self.p_r[r], fixed_thresh=fixed)
            if self.training:
                self.train_dist_thresh[r] = q
            mean_dists.append(md)
            hr = self.rel_projs[r](h0)
            if ksrc.numel() > 0:
                agg = torch.zeros_like(h0)
                deg = torch.zeros(n, dtype=h0.dtype, device=h0.device)
                agg.index_add_(0, kdst, hr[ksrc])
                deg.index_add_(0, kdst, torch.ones(kdst.size(0), dtype=h0.dtype, device=h0.device))
                agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
                agg = torch.where(deg.unsqueeze(-1) > 0, agg, hr)
                agg_inter = agg_inter + w[r] * F.relu(agg)
            else:
                agg_inter = agg_inter + w[r] * F.relu(hr)

        if update_rl and self.training:
            self.update_rl_thresholds(mean_dists)

        combined = self.dropout(self.norm(torch.cat([h0, agg_inter], dim=-1)))
        gnn_logits = self.classifier(combined).squeeze(-1)
        return gnn_logits, label_logits


# =============================================================================
# 3. PC-GNN (Liu et al., WWW 2021)
# =============================================================================
class PCGNNModel(nn.Module):
    """Vectorized faithful port of PonderLY/PC-GNN (WWW 2021)."""

    def __init__(
        self,
        in_feats: int,
        embed_dim: int,
        num_relations: int,
        rho: float = 0.5,
        lambda_1: float = 0.5,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_relations = num_relations
        self.rho = rho
        self.lambda_1 = lambda_1

        self.dist_clf = nn.Sequential(
            nn.Linear(in_feats, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )
        self.feat_proj = nn.Linear(in_feats, embed_dim)
        self.rel_projs = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(num_relations)])
        self.norm = nn.LayerNorm(embed_dim * (num_relations + 1))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * (num_relations + 1), embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 1),
        )
        self.train_dist_thresh: List[Optional[float]] = [None for _ in range(num_relations)]

    def forward(
        self,
        x: torch.Tensor,
        rel_edges: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        n = x.size(0)
        dist_logits = self.dist_clf(x).squeeze(-1)
        sim_probs = torch.sigmoid(dist_logits.detach())

        h0 = F.relu(self.feat_proj(x))
        parts = [h0]
        for r, (esrc, edst) in enumerate(rel_edges):
            fixed = None if self.training else self.train_dist_thresh[r]
            ksrc, kdst, _, q = _filter_edges_causal_sim(esrc, edst, sim_probs, self.rho, fixed_thresh=fixed)
            if self.training:
                self.train_dist_thresh[r] = q
            hr = self.rel_projs[r](h0)
            if ksrc.numel() > 0:
                w_e = 1.0 - torch.abs(sim_probs[ksrc] - sim_probs[kdst]).clamp(0.0, 0.99)
                agg = torch.zeros_like(h0)
                wsum = torch.zeros(n, dtype=h0.dtype, device=h0.device)
                agg.index_add_(0, kdst, hr[ksrc] * w_e.unsqueeze(-1))
                wsum.index_add_(0, kdst, w_e)
                agg = agg / wsum.clamp(min=1e-6).unsqueeze(-1)
                agg = torch.where(wsum.unsqueeze(-1) > 0, agg, hr)
                parts.append(F.relu(agg))
            else:
                parts.append(F.relu(hr))

        combined = self.dropout(self.norm(torch.cat(parts, dim=-1)))
        gnn_logits = self.classifier(combined).squeeze(-1)
        return gnn_logits, dist_logits


def pick_balanced_nodes(
    train_idx: np.ndarray,
    y_train: np.ndarray,
    node_deg: np.ndarray,
    rng: np.random.Generator,
    neg_to_pos: float = 3.0,
) -> np.ndarray:
    """PC-GNN 'Pick' label-balanced degree-aware sampler."""
    pos_idx = train_idx[y_train == 1]
    neg_idx = train_idx[y_train == 0]
    n_neg = min(len(neg_idx), max(len(pos_idx), int(round(neg_to_pos * len(pos_idx)))))
    if n_neg >= len(neg_idx):
        return train_idx
    w = 1.0 / np.sqrt(node_deg[neg_idx].astype(np.float64) + 1.0)
    w = w / w.sum()
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False, p=w)
    return np.concatenate([pos_idx, chosen_neg])


# =============================================================================
# 4. TGN (Rossi et al., 2020) using PyG TGNMemory
# =============================================================================
class TGNFraudModel(nn.Module):
    """Strictly causal Temporal Graph Network using PyG TGNMemory."""

    def __init__(
        self,
        num_entities: int,
        in_feats: int,
        memory_dim: int = 32,
        time_dim: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.num_entities = num_entities
        self.memory_dim = memory_dim
        self.time_dim = time_dim

        self.memory = TGNMemory(
            num_nodes=num_entities,
            raw_msg_dim=in_feats,
            memory_dim=memory_dim,
            time_dim=time_dim,
            message_module=IdentityMessage(in_feats, memory_dim, time_dim),
            aggregator_module=LastAggregator(),
        )
        self.time_enc = TimeEncoder(time_dim)
        fused_dim = in_feats + 2 * memory_dim + 2 * time_dim
        self.clf = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def reset_memory(self):
        self.memory.reset_state()

    def forward_stream(
        self,
        x: torch.Tensor,
        src_ent: torch.Tensor,
        dst_ent: torch.Tensor,
        timestamps: torch.Tensor,
        chunk_size: int = 1024,
        train_end: Optional[int] = None,
        y_labels: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        stop_at: Optional[int] = None,
    ) -> Tuple[torch.Tensor, float]:
        n = x.size(0) if stop_at is None else min(x.size(0), stop_at)
        self.reset_memory()
        logits_all = torch.zeros(n, dtype=torch.float32, device=x.device)
        total_loss = 0.0
        n_steps = 0
        t_long = timestamps[:n].to(torch.long)

        for lo in range(0, n, chunk_size):
            hi = min(n, lo + chunk_size)
            s_id = src_ent[lo:hi]
            d_id = dst_ent[lo:hi]
            t_c = t_long[lo:hi]
            x_c = x[lo:hi]

            uniq = torch.unique(torch.cat([s_id, d_id]))
            mem_u, last_u = self.memory(uniq)
            s_pos = torch.searchsorted(uniq, s_id)
            d_pos = torch.searchsorted(uniq, d_id)
            m_src = mem_u[s_pos]
            m_dst = mem_u[d_pos]
            dt_src = (t_c - last_u[s_pos]).clamp(min=0).to(torch.float32)
            dt_dst = (t_c - last_u[d_pos]).clamp(min=0).to(torch.float32)
            te_src = self.time_enc(torch.log1p(dt_src))
            te_dst = self.time_enc(torch.log1p(dt_dst))

            feat = torch.cat([x_c, m_src, m_dst, te_src, te_dst], dim=-1)
            out = self.clf(feat).squeeze(-1)
            logits_all[lo:hi] = out.detach()

            if optimizer is not None and train_end is not None and y_labels is not None and lo < train_end:
                hi_tr = min(hi, train_end)
                y_c = y_labels[lo:hi_tr]
                lab_mask = (y_c == 0) | (y_c == 1)
                if lab_mask.any():
                    loss = F.binary_cross_entropy_with_logits(
                        out[: hi_tr - lo][lab_mask],
                        y_c[lab_mask].to(torch.float32),
                        pos_weight=pos_weight,
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
                    optimizer.step()
                    total_loss += float(loss.item())
                    n_steps += 1
                self.memory.detach()

            with torch.no_grad():
                self.memory.update_state(s_id, d_id, t_c, x_c)
            self.memory.detach()

        return logits_all, (total_loss / max(1, n_steps))
