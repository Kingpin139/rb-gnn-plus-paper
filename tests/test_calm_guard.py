"""Unit tests for the label-free smooth calm-period guard and K=20 TemporalGRUGNN."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from hybrid_fraud.config import get_calm_guard_config, load_config
from hybrid_fraud.models import CalmGuardConfig, CalmPeriodGuard, TemporalGRUGNN

REPO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "config.yaml"


def _make_val_scores(n: int = 1200, seed: int = 0):
    rng = np.random.default_rng(seed)
    p_lgbm = rng.uniform(0.05, 0.45, size=n)
    p_gru = rng.uniform(0.02, 0.85, size=n)
    p_gru[500:700] = rng.uniform(0.60, 0.96, size=200)
    return p_lgbm, p_gru


def test_causality_perturbing_at_or_after_t_leaves_gate_unchanged():
    p_l_val, p_g_val = _make_val_scores()
    guard = CalmPeriodGuard(CalmGuardConfig(window_size=50)).fit(p_l_val, p_g_val)

    rng = np.random.default_rng(42)
    n = 400
    p_l = rng.uniform(0.05, 0.45, size=n)
    p_g = rng.uniform(0.02, 0.95, size=n)

    orig_score, orig_w, orig_sig = guard.score(p_l, p_g, return_details=True)

    for t in [0, 1, 25, 50, 120, 250, 399]:
        p_g_pert = p_g.copy()
        p_g_pert[t:] = rng.uniform(0.0, 1.0, size=n - t)
        sig_pert = guard.compute_wave_signal(p_g_pert)
        w_pert = guard.compute_gate_weights(p_g_pert)
        assert sig_pert[t] == orig_sig[t]
        assert w_pert[t] == orig_w[t]

        if t + 1 < n:
            p_l_after = p_l.copy()
            p_g_after = p_g.copy()
            p_l_after[t + 1 :] = rng.uniform(0.0, 1.0, size=n - t - 1)
            p_g_after[t + 1 :] = rng.uniform(0.0, 1.0, size=n - t - 1)
            score_after = guard.score(p_l_after, p_g_after)
            assert score_after[t] == orig_score[t]


def test_calm_input_stays_on_lightgbm_fallback():
    p_l_val, p_g_val = _make_val_scores()
    guard = CalmPeriodGuard(CalmGuardConfig(window_size=50)).fit(p_l_val, p_g_val)

    n = 300
    p_l_calm = np.linspace(0.08, 0.40, n)
    p_g_calm = np.full(n, guard.gru_prob_threshold * 0.25)

    s_gated, w, sig = guard.score(p_l_calm, p_g_calm, return_details=True)
    s_lgbm = guard.standardize_lgbm(p_l_calm)

    assert np.all(sig == 0.0)
    assert np.all(w == 0.0)
    np.testing.assert_allclose(s_gated, s_lgbm, atol=1e-12)


def test_wave_input_shifts_gate_toward_gru():
    p_l_val, p_g_val = _make_val_scores()
    guard = CalmPeriodGuard(CalmGuardConfig(window_size=50)).fit(p_l_val, p_g_val)

    n = 300
    p_l = np.full(n, 0.20)
    p_g = np.full(n, 0.10)
    p_g[100:] = 0.99

    s_gated, w, _ = guard.score(p_l, p_g, return_details=True)
    s_lgbm = guard.standardize_lgbm(p_l)
    s_gru = guard.standardize_gru(p_g)

    assert np.all(w[:101] == 0.0)
    assert np.all(w[160:] == 1.0)
    np.testing.assert_allclose(s_gated[160:], s_gru[160:], atol=1e-12)
    assert float(s_gated[200]) > float(s_lgbm[200])


def test_disabled_guard_always_falls_back_to_lightgbm():
    p_l_val, p_g_val = _make_val_scores()
    cfg = CalmGuardConfig(enabled=False, window_size=50)
    guard = CalmPeriodGuard(cfg).fit(p_l_val, p_g_val)

    p_l = np.full(120, 0.25)
    p_g = np.full(120, 0.99)
    s_gated, w, _ = guard.score(p_l, p_g, return_details=True)
    assert np.all(w == 0.0)
    np.testing.assert_allclose(s_gated, guard.standardize_lgbm(p_l), atol=1e-12)


def test_config_and_guard_round_trip():
    yaml_cfg = get_calm_guard_config(load_config(REPO_CONFIG))
    cfg = CalmGuardConfig.from_dict(yaml_cfg)
    assert cfg.enabled is True
    assert cfg.gru_history_k == 20
    assert cfg.window_size == 200
    assert cfg.wave_quantile_lo == pytest.approx(0.85)
    assert cfg.wave_quantile_hi == pytest.approx(0.98)

    cfg_rt = CalmGuardConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert cfg_rt == cfg

    p_l_val, p_g_val = _make_val_scores()
    guard = CalmPeriodGuard(cfg).fit(p_l_val, p_g_val)
    guard_rt = CalmPeriodGuard.from_dict(json.loads(json.dumps(guard.to_dict())))

    rng = np.random.default_rng(7)
    p_l = rng.uniform(0.05, 0.45, size=250)
    p_g = rng.uniform(0.02, 0.95, size=250)
    np.testing.assert_array_equal(guard.score(p_l, p_g), guard_rt.score(p_l, p_g))


def test_temporal_gru_gnn_k20_forward_and_causality():
    torch.manual_seed(0)
    model = TemporalGRUGNN(in_dim=8, hidden_dim=16, out_dim=2)
    assert model.k_recent == 20
    model.eval()

    x = torch.randn(10, 8)
    src_past = torch.arange(25) % 9
    dst_past = torch.full((25,), 9, dtype=torch.long)
    t_past = torch.linspace(1.0, 99.0, 25)

    ei_past = torch.stack([src_past, dst_past], dim=0)
    with torch.no_grad():
        out_past = model(x, ei_past, t_past, query_time=100.0, time_scale=100.0)
    assert out_past.shape == (10, 2)

    ei_with_future = torch.cat([ei_past, torch.tensor([[0, 1, 2], [9, 9, 9]])], dim=1)
    t_with_future = torch.cat([t_past, torch.tensor([101.0, 150.0, 200.0])])
    with torch.no_grad():
        out_future = model(x, ei_with_future, t_with_future, query_time=100.0, time_scale=100.0)
    torch.testing.assert_close(out_past, out_future, atol=0.0, rtol=0.0)
