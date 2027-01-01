#!/usr/bin/env python3
"""Shared utilities for RG-87 standard fraud/temporal GNN baselines."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(paths.SCORECARD_DIR))
import bank_scorer as BS  # noqa: E402

OUT_DIR = Path(str(paths.BASELINES_DIR))
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_reference_models(dataset: str) -> Dict[str, Any]:
    """Load exact reference per-seed scorecards from rg80/rg82/rg83."""
    if dataset == "sffsd":
        d82 = json.load(open(str(paths.LONGRANGE_OUT) + "/sffsd_longrange_results.json"))
        return {
            "LightGBM": d82["models"]["lgbm_causal_ref"],
            "K20 + Guard": d82["models"]["main_k20_guard"],
            "FULL RB-GNN+": d82["models"]["stage2_resid_ABC_plus_k20_guard"],
        }
    elif dataset == "ieee":
        d82 = json.load(open(str(paths.LONGRANGE_OUT) + "/ieee_longrange_results.json"))
        return {
            "LightGBM": d82["models"]["lgbm_scorecard_ref"],
            "K20 + Guard": d82["models"]["main_k20_guard"],
            "FULL RB-GNN+": d82["models"]["stage2_resid_ABC_plus_k20_guard"],
        }
    elif dataset == "ibm_aml":
        d83 = json.load(open(str(paths.FULL_ARCH_OUT) + "/ibm_aml_full_results.json"))
        return {
            "LightGBM": d83["models"]["lightgbm_causal"],
            "K20 + Guard": d83["models"]["new_gru_k20_guard"],
            "FULL RB-GNN+": d83["models"]["full_arch_longrange_k20_guard"],
        }
    elif dataset == "elliptic":
        d83 = json.load(open(str(paths.FULL_ARCH_OUT) + "/elliptic_full_results.json"))
        return {
            "LightGBM": d83["models"]["lightgbm_causal"],
            "K20 + Guard": d83["models"]["new_gru_k20_guard"],
            "FULL RB-GNN+": d83["models"]["full_arch_longrange_k20_guard"],
        }
    raise ValueError(f"Unknown dataset: {dataset}")


def build_causal_rel_edges(
    entity_arrays: Dict[str, np.ndarray],
    k_recent: int = 20,
    max_nodes: Optional[int] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Build strictly causal directed edges (src < dst) for each entity relation.
    For each transaction dst, links up to k_recent most recent prior transactions
    sharing the same valid entity value (value != '' and != -1 and != 'nan').
    Returns dict[rel_name] -> (src_idx int32, dst_idx int32).
    """
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for rel, arr in entity_arrays.items():
        n = len(arr) if max_nodes is None else min(len(arr), max_nodes)
        # Map values to integer codes for fast lookup
        # Use dict of key -> circular list / deque of last k_recent indices
        src_list = []
        dst_list = []
        hist: Dict[Any, List[int]] = {}
        for i in range(n):
            v = arr[i]
            if v is None or v == "" or v == -1 or (isinstance(v, float) and np.isnan(v)):
                continue
            prev = hist.get(v)
            if prev is not None:
                # Link all stored prior indices (up to k_recent)
                for u in prev:
                    src_list.append(u)
                    dst_list.append(i)
                if len(prev) >= k_recent:
                    prev.pop(0)
                prev.append(i)
            else:
                hist[v] = [i]
        out[rel] = (
            np.asarray(src_list, dtype=np.int32),
            np.asarray(dst_list, dtype=np.int32),
        )
    return out


def format_metric_row(name: str, res: Dict[str, Any]) -> str:
    s = res["summary"]
    return (
        f"| {name} | {res['n_seeds']} | "
        f"{s['top5_frauds_caught']['mean']:.1f} | "
        f"{s['overall_fa_per_1k_normal']['mean']:.2f} | "
        f"{s['calm_fa_per_1k_normal']['mean']:.2f} | "
        f"{s['pr_auc']['mean']:.5f} |"
    )


if __name__ == "__main__":
    for ds in ["sffsd", "ieee", "ibm_aml", "elliptic"]:
        refs = load_reference_models(ds)
        print(f"=== {ds.upper()} ===")
        for k, v in refs.items():
            print(format_metric_row(k, v))
