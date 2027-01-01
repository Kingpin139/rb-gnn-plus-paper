"""Configuration loading (YAML file + environment overrides)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

#: Environment variable pointing at the YAML config file.
CONFIG_ENV_VAR = "HFI_CONFIG"
DEFAULT_CONFIG_PATH = Path("config/config.yaml")

#: ``NEO4J_*`` environment variables override the ``neo4j`` section of the YAML file.
_NEO4J_ENV = {
    "NEO4J_URI": "uri",
    "NEO4J_USER": "user",
    "NEO4J_PASSWORD": "password",
    "NEO4J_DATABASE": "database",
}

DEFAULT_THRESHOLDS = {"approve": 0.30, "review": 0.65}


def load_config(path: Union[str, Path, None] = None) -> Dict[str, Any]:
    """
    Load the YAML configuration.

    Resolution order for the file: explicit ``path`` → ``$HFI_CONFIG`` →
    ``config/config.yaml`` (relative to the working directory). A missing file yields
    an empty config (callers fall back to built-in defaults). ``NEO4J_*`` environment
    variables override the corresponding ``neo4j`` keys.
    """
    resolved: Optional[Path] = Path(path) if path else None
    if resolved is None:
        env = os.environ.get(CONFIG_ENV_VAR)
        resolved = Path(env) if env else DEFAULT_CONFIG_PATH

    config: Dict[str, Any] = {}
    if resolved.is_file():
        with resolved.open("r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh) or {}

    neo4j_cfg = dict(config.get("neo4j") or {})
    for env_name, key in _NEO4J_ENV.items():
        if env_name in os.environ:
            neo4j_cfg[key] = os.environ[env_name]
    if neo4j_cfg:
        config["neo4j"] = neo4j_cfg
    return config


def get_thresholds(config: Dict[str, Any]) -> Dict[str, float]:
    """Return the ``approve`` / ``review`` decision thresholds from a config dict."""
    cfg = config.get("risk_thresholds") or {}
    return {k: float(cfg.get(k, v)) for k, v in DEFAULT_THRESHOLDS.items()}


DEFAULT_CALM_GUARD: Dict[str, Any] = {
    "enabled": True,
    "gru_history_k": 20,
    "window_size": 200,
    "val_score_quantile": 0.95,
    "wave_quantile_lo": 0.85,
    "wave_quantile_hi": 0.98,
    "eps": 1e-6,
}


def get_calm_guard_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return the calm_guard settings from a config dict, filled with defaults."""
    cfg = config.get("calm_guard") or {}
    merged = dict(DEFAULT_CALM_GUARD)
    for k in DEFAULT_CALM_GUARD:
        if k in cfg:
            merged[k] = cfg[k]
    return merged


DEFAULT_LONG_RANGE: Dict[str, Any] = {
    "enabled": True,
    "feature_groups": ["A", "B", "C"],
    "label_delay": 2592000.0,
    "max_hops": 3,
    "n_estimators": 500,
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_child_samples": 30,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "early_stopping_rounds": 40,
    "alpha_grid_max": 1.5,
    "alpha_grid_steps": 31,
    "min_val_pr_gain": 1.0e-4,
    "random_state": 42,
    "eps": 1.0e-6,
}


def get_long_range_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Return the long_range settings from a config dict, filled with defaults."""
    cfg = config.get("long_range") or {}
    merged = dict(DEFAULT_LONG_RANGE)
    for k in DEFAULT_LONG_RANGE:
        if k in cfg:
            merged[k] = cfg[k]
    return merged
