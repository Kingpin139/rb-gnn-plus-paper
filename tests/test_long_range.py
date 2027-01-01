"""Unit tests for strictly causal long-range A/B/C features and Stage-2 residual layer."""

from __future__ import annotations

import numpy as np
import pytest

from hybrid_fraud.config import get_long_range_config, load_config
from hybrid_fraud.data.long_range_features import (
    LongRangeFeatureConfig,
    extract_long_range_features,
    verify_long_range_feature_causality,
)
from hybrid_fraud.models.calm_guard import CalmGuardConfig
from hybrid_fraud.models.long_range import (
    LongRangeConfig,
    LongRangeGuardedPipeline,
    LongRangeResidualStage,
)


def _make_synthetic_stream(n: int = 240, seed: int = 7):
    rng = np.random.default_rng(seed)
    times = np.cumsum(rng.integers(1, 25, size=n)).astype(np.float64)
    # Inject a few equal-timestamp ties to test tie-safe causality
    if n > 50:
        times[50] = times[49]
    if n > 120:
        times[120] = times[119]
    amounts = np.exp(rng.normal(3.5, 0.8, size=n))
    accounts = [f"A{i % 18}" for i in rng.integers(0, 18, size=n)]
    devices = [f"D{i % 10}" if (i % 5 != 0) else "" for i in rng.integers(0, 10, size=n)]
    addrs = [f"L{i % 8}" for i in rng.integers(0, 8, size=n)]
    # Fraud correlates with specific accounts/devices so Stage-2 can learn a real signal
    risky = np.array(
        [
            1 if (a in {"A0", "A1", "A2"} or d == "D0") else 0
            for a, d in zip(accounts, devices, strict=True)
        ]
    )
    prob = np.where(risky == 1, 0.55, 0.08)
    labels = (rng.random(n) < prob).astype(np.int32)
    return times, amounts, accounts, {"device": devices, "address": addrs}, labels


def test_feature_causality_and_tie_safety() -> None:
    times, amounts, accounts, linked, labels = _make_synthetic_stream(220, seed=11)
    cfg = LongRangeFeatureConfig(
        label_delay=120.0,
        cycle_periods=(50.0, 200.0),
        probe_window_min=20.0,
        probe_window_max=300.0,
        dormancy_threshold=250.0,
    )
    for probe in (49, 50, 119, 120, 180):
        res = verify_long_range_feature_causality(
            times, amounts, accounts, linked, labels, probe_idx=probe, config=cfg
        )
        assert res["passed"] is True
        assert res["max_future_delta"] == 0.0
        assert res["max_label_delay_delta"] == 0.0


def test_label_delay_strictly_respected_and_takes_effect_after_delay() -> None:
    # 4 transactions on same account A0 and device D0 at t = 0, 50, 99, 150
    times = np.array([0.0, 50.0, 99.0, 150.0])
    amounts = np.array([100.0, 100.0, 100.0, 100.0])
    accounts = ["A0", "A0", "A0", "A0"]
    linked = {"device": ["D0", "D0", "D0", "D0"]}
    cfg = LongRangeFeatureConfig(
        enabled_groups=("B",), label_delay=100.0, init_prior=0.1, smoothing_k=10.0
    )

    r_neg = extract_long_range_features(
        times, amounts, accounts, linked, labels=[0, 0, 0, 0], config=cfg
    )
    r_pos = extract_long_range_features(
        times, amounts, accounts, linked, labels=[1, 0, 0, 0], config=cfg
    )

    # At t=50 and t=99 (< 0 + 100), label from t=0 is NOT yet resolved -> exact match
    assert np.array_equal(r_neg.features[:3], r_pos.features[:3])
    # At t=150 (>= 0 + 100), label from t=0 IS resolved -> Group B risky contact feature increases
    idx_max_fr = r_pos.feature_names.index("B_past_linked_max_fr_del")
    assert r_pos.features[3, idx_max_fr] > r_neg.features[3, idx_max_fr]

    # label_allowed_end_idx=0 blocks all labels even after delay
    cfg_no_lbl = LongRangeFeatureConfig(
        enabled_groups=("B",),
        label_delay=100.0,
        init_prior=0.1,
        smoothing_k=10.0,
        label_allowed_end_idx=0,
    )
    r_blocked = extract_long_range_features(
        times, amounts, accounts, linked, labels=[1, 1, 1, 1], config=cfg_no_lbl
    )
    r_zeros = extract_long_range_features(
        times, amounts, accounts, linked, labels=[0, 0, 0, 0], config=cfg_no_lbl
    )
    assert np.array_equal(r_blocked.features, r_zeros.features)


def test_feature_groups_and_hop_selection() -> None:
    times, amounts, accounts, linked, labels = _make_synthetic_stream(80, seed=3)
    r_a = extract_long_range_features(
        times, amounts, accounts, linked, labels, LongRangeFeatureConfig(enabled_groups=("A",))
    )
    r_c2 = extract_long_range_features(
        times,
        amounts,
        accounts,
        linked,
        labels,
        LongRangeFeatureConfig(enabled_groups=("C",), max_hops=2),
    )
    r_c3 = extract_long_range_features(
        times,
        amounts,
        accounts,
        linked,
        labels,
        LongRangeFeatureConfig(enabled_groups=("C",), max_hops=3),
    )

    assert set(r_a.group_indices.keys()) == {"A"}
    assert all(n.startswith("A_") for n in r_a.feature_names)
    assert "C_3hop_risk_mean" not in r_c2.feature_names
    assert "C_3hop_risk_mean" in r_c3.feature_names
    assert r_c3.features.shape[1] == r_c2.features.shape[1] + 2


def test_stage2_fallback_when_disabled_or_zero_weight() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(120, 6)).astype(np.float32)
    y_tr = rng.integers(0, 2, size=120)
    p1_tr = rng.uniform(0.05, 0.95, size=120)
    X_va = rng.normal(size=(60, 6)).astype(np.float32)
    y_va = rng.integers(0, 2, size=60)
    p1_va = rng.uniform(0.05, 0.95, size=60)

    # 1. Disabled -> exact Stage-1 pass-through
    st_off = LongRangeResidualStage(LongRangeConfig(enabled=False))
    st_off.fit(X_tr, y_tr, p1_tr, X_va, y_va, p1_va)
    assert st_off.alpha_ == 0.0
    assert np.allclose(st_off.predict_proba(X_va, p1_va), p1_va, atol=0.0)

    # 2. Pure noise + high min_val_pr_gain -> alpha_ == 0.0 -> exact pass-through
    st_zero = LongRangeResidualStage(
        LongRangeConfig(enabled=True, n_estimators=20, min_val_pr_gain=0.99)
    )
    st_zero.fit(X_tr, y_tr, p1_tr, X_va, y_va, p1_va)
    assert st_zero.alpha_ == 0.0
    assert np.allclose(st_zero.predict_proba(X_va, p1_va), p1_va, atol=0.0)


def test_config_round_trip_and_yaml_loader() -> None:
    cfg = LongRangeConfig(enabled=True, feature_groups=("A", "C"), label_delay=1000.0, max_hops=2)
    restored = LongRangeConfig.from_dict(cfg.to_dict())
    assert restored == cfg

    yaml_cfg = load_config()
    lr_dict = get_long_range_config(yaml_cfg)
    parsed = LongRangeConfig.from_dict(lr_dict)
    assert parsed.enabled is True
    assert parsed.feature_groups == ("A", "B", "C")
    assert parsed.max_hops == 3
    assert parsed.label_delay == pytest.approx(2_592_000.0)


def test_end_to_end_pipeline_smoke_and_guard_causality() -> None:
    times, amounts, accounts, linked, labels = _make_synthetic_stream(360, seed=19)
    feat_cfg = LongRangeFeatureConfig(
        label_delay=100.0,
        cycle_periods=(50.0, 200.0),
        probe_window_min=20.0,
        probe_window_max=300.0,
        dormancy_threshold=250.0,
    )
    X_lr = extract_long_range_features(times, amounts, accounts, linked, labels, feat_cfg).features

    rng = np.random.default_rng(19)
    # Synthetic Stage-1 causal probabilities and K=20 GRU probabilities
    p_stage1 = np.clip(0.15 + 0.35 * labels + rng.normal(0, 0.12, size=len(labels)), 0.01, 0.99)
    p_gru = np.clip(0.12 + 0.45 * labels + rng.normal(0, 0.12, size=len(labels)), 0.01, 0.99)

    tr_end, va_end = 180, 270
    pipe = LongRangeGuardedPipeline(
        long_range_config=LongRangeConfig(
            n_estimators=30, num_leaves=7, min_child_samples=10, min_val_pr_gain=0.0
        ),
        guard_config=CalmGuardConfig(enabled=True, window_size=20),
    )
    pipe.fit(
        X_lr[:tr_end],
        labels[:tr_end],
        p_stage1[:tr_end],
        X_lr[tr_end:va_end],
        labels[tr_end:va_end],
        p_stage1[tr_end:va_end],
        p_gru[tr_end:va_end],
    )
    s_gated, p_s2, w, sig = pipe.score(
        X_lr[va_end:], p_stage1[va_end:], p_gru[va_end:], return_details=True
    )
    n_te = len(labels) - va_end
    assert s_gated.shape == (n_te,)
    assert p_s2.shape == (n_te,)
    assert np.all((p_s2 > 0.0) & (p_s2 < 1.0))
    assert np.all((w >= 0.0) & (w <= 1.0))
    assert np.all(np.isfinite(s_gated))

    # Guard causality: perturbing test rows strictly after t=40 leaves score at t=40 unchanged
    p_gru_pert = p_gru[va_end:].copy()
    p_gru_pert[41:] = rng.uniform(0.0, 1.0, size=n_te - 41)
    s_pert = pipe.score(X_lr[va_end:], p_stage1[va_end:], p_gru_pert)
    assert abs(float(s_pert[40] - s_gated[40])) == 0.0
