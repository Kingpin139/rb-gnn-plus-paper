#!/usr/bin/env python3
"""Consolidate all five dataset bank-terms scorecards into CSV, JSON, and plain-language REPORT.md."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(next(d for d in _Path(__file__).resolve().parents if (d / 'paths.py').exists())))
import paths  # noqa: E402  (configurable data/output locations)
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

DIR = Path(str(paths.SCORECARD_DIR))
DATASETS = [
    ("S-FFSD", "sffsd_scorecard.json"),
    ("IEEE-CIS", "ieee_cis_scorecard.json"),
    ("IBM AML (HI-Small)", "ibm_aml_scorecard.json"),
    ("Elliptic++", "elliptic_scorecard.json"),
    ("PaySim", "paysim_scorecard.json"),
]
MODEL_ORDER = [
    ("recency_rules", "Recency / simple rules"),
    ("lightgbm_causal", "(a) LightGBM (causal features)"),
    ("prev_gru_k5_no_guard", "(b) Prev fusion (GRU K=5, no guard)"),
    ("new_gru_k20_guard", "(c) New model (GRU K=20 + guard)"),
]


def fmt_mm(d: Dict[str, float], dec: int = 1, int_mm: bool = False) -> str:
    m, lo, hi = d["mean"], d["min"], d["max"]
    if abs(hi - lo) < 1e-9:
        return f"{m:.{dec}f}"
    if int_mm:
        return f"{m:.{dec}f} [{lo:.0f}-{hi:.0f}]"
    return f"{m:.{dec}f} [{lo:.{dec}f}-{hi:.{dec}f}]"


def main():
    all_data: Dict[str, Any] = {}
    per_seed_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for label, fname in DATASETS:
        p = DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        with open(p) as f:
            j = json.load(f)
        all_data[label] = j

        for mkey, mlabel in MODEL_ORDER:
            if mkey not in j["models"]:
                continue
            m = j["models"][mkey]
            s = m["summary"]
            summary_rows.append({
                "dataset": label,
                "model_key": mkey,
                "model": mlabel,
                "n_seeds": m["n_seeds"],
                "test_n": m["test_n"],
                "test_frauds": m["test_frauds"],
                "top5_alerts": m["top5_alerts"],
                "top5_frauds_caught_mean": round(s["top5_frauds_caught"]["mean"], 2),
                "top5_frauds_caught_min": round(s["top5_frauds_caught"]["min"], 2),
                "top5_frauds_caught_max": round(s["top5_frauds_caught"]["max"], 2),
                "top5_frauds_per_100_mean": round(s["top5_frauds_per_100_alerts"]["mean"], 2),
                "top5_share_all_frauds_pct_mean": round(s["top5_share_of_all_frauds_pct"]["mean"], 2),
                "overall_fa_per_1k_mean": round(s["overall_fa_per_1k_normal"]["mean"], 2),
                "calm_fa_per_1k_mean": round(s["calm_fa_per_1k_normal"]["mean"], 2),
                "caught_at_lgbm_calm_fa_mean": round(s["frauds_caught_at_lgbm_calm_fa"]["mean"], 2),
                "caught_at_lgbm_overall_fa_mean": round(s["frauds_caught_at_lgbm_overall_fa"]["mean"], 2),
                "first25_peak_mean": round(s["first25_peak_frauds_caught"]["mean"], 2),
                "pr_auc_mean": round(s["pr_auc"]["mean"], 5),
                "pr_auc_min": round(s["pr_auc"]["min"], 5),
                "pr_auc_max": round(s["pr_auc"]["max"], 5),
            })
            for row in m["per_seed"]:
                r = {"dataset": label, "model_key": mkey, "model": mlabel}
                r.update(row)
                per_seed_rows.append(r)

    # Save CSVs & consolidated JSON
    with open(DIR / "scorecard_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with open(DIR / "scorecard_all_seeds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)

    with open(DIR / "scorecard_consolidated.json", "w") as f:
        json.dump(all_data, f, indent=2)

    # Print consolidated markdown table for quick inspection
    print("| Dataset | Model | Seeds | Top-5% Alerts | Frauds Caught (Top-5%) | Frauds / 100 Alerts | Share of All Frauds | Overall FA / 1k Normal | Calmest-Period FA / 1k | Caught @ LGBM Calm FA | Caught @ LGBM Overall FA | PR-AUC |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, _ in DATASETS:
        j = all_data[label]
        for mkey, mlabel in MODEL_ORDER:
            if mkey not in j["models"]:
                continue
            m = j["models"][mkey]
            s = m["summary"]
            print(
                f"| {label} | {mlabel} | {m['n_seeds']} | {m['top5_alerts']:,} | "
                f"{fmt_mm(s['top5_frauds_caught'], 1, True)} | "
                f"{s['top5_frauds_per_100_alerts']['mean']:.1f} | "
                f"{s['top5_share_of_all_frauds_pct']['mean']:.1f}% | "
                f"{s['overall_fa_per_1k_normal']['mean']:.1f} | "
                f"{s['calm_fa_per_1k_normal']['mean']:.1f} | "
                f"{fmt_mm(s['frauds_caught_at_lgbm_calm_fa'], 1, True)} | "
                f"{fmt_mm(s['frauds_caught_at_lgbm_overall_fa'], 1, True)} | "
                f"{fmt_mm(s['pr_auc'], 4)} |"
            )

    print("\n=== SEED WINS & LEAK GATES ===")
    for label, _ in DATASETS:
        j = all_data[label]
        print(f"{label}: wins={j['seed_wins']} | gates={j['leak_gates']}")


if __name__ == "__main__":
    main()
