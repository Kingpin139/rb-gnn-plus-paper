"""Sequential Stage-2 long-range dependency residual layer and guarded pipeline.

Sits between the causal layer (LightGBM on leak-free causal features) and the
CalmPeriodGuard / K=20 temporal GRU wave engine:

  1. Stage 1 (Causal layer) produces out-of-fold / validation / test fraud probabilities.
  2. Stage 2 (LongRangeResidualStage) trains a complementary residual booster on
     strictly past-only long-range features (Periodicity A, Delayed Cause-and-Effect B,
     2-3 Hop Graph C) plus the Stage-1 causal logit, initialized with init_score =
     stage1_logit. Its shrinkage weight alpha_ >= 0 is tuned strictly on validation.
     When disabled or when Stage 2 does not beat Stage 1 on validation PR-AUC (as on
     steady IEEE-CIS card traffic), alpha_ is set to 0.0 for an exact fallback.
  3. LongRangeGuardedPipeline feeds the Stage-2 probabilities as the calm-period
     base into CalmPeriodGuard alongside the K=20 temporal GRU wave engine.

Concept inspired by Shenyang (Andy) Huang et al., T-GRAB (KDD 2026, arXiv:2507.10183).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score

from .calm_guard import CalmGuardConfig, CalmPeriodGuard


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(z, dtype=np.float64), -30.0, 30.0)))


@dataclass(frozen=True)
class LongRangeConfig:
    """Configuration for the sequential Stage-2 long-range residual layer."""

    enabled: bool = True
    feature_groups: Tuple[str, ...] = ("A", "B", "C")
    label_delay: float = 2_592_000.0
    max_hops: int = 3
    n_estimators: int = 500
    learning_rate: float = 0.03
    num_leaves: int = 15
    min_child_samples: int = 30
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    early_stopping_rounds: int = 40
    alpha_grid_max: float = 1.5
    alpha_grid_steps: int = 31
    min_val_pr_gain: float = 1e-4
    random_state: int = 42
    eps: float = 1e-6

    def __post_init__(self) -> None:
        valid = {"A", "B", "C"}
        if not self.feature_groups or any(g not in valid for g in self.feature_groups):
            raise ValueError(f"feature_groups must be a non-empty subset of {sorted(valid)}")
        if self.label_delay < 0.0:
            raise ValueError("label_delay must be >= 0")
        if self.max_hops not in (2, 3):
            raise ValueError("max_hops must be 2 or 3")
        if self.n_estimators < 1 or self.num_leaves < 2:
            raise ValueError("n_estimators must be >= 1 and num_leaves >= 2")
        if self.alpha_grid_max < 0.0 or self.alpha_grid_steps < 2:
            raise ValueError("alpha_grid_max must be >= 0 and alpha_grid_steps >= 2")
        if self.min_val_pr_gain < 0.0:
            raise ValueError("min_val_pr_gain must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["feature_groups"] = list(self.feature_groups)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LongRangeConfig:
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in valid_fields}
        if "feature_groups" in kwargs and not isinstance(kwargs["feature_groups"], tuple):
            kwargs["feature_groups"] = tuple(kwargs["feature_groups"])
        return cls(**kwargs)


class LongRangeResidualStage:
    """Complementary sequential Stage-2 residual booster on long-range A/B/C features.

    Trained with init_score = stage1_oof_logit so trees focus strictly on errors and
    borderline cases missed by Stage 1. Validation-tuned shrinkage alpha_ guarantees
    a clean exact fallback to Stage 1 whenever long-range features do not improve PR-AUC.
    """

    def __init__(self, config: Optional[LongRangeConfig] = None) -> None:
        self.config = config or LongRangeConfig()
        self._fitted: bool = False
        self._booster: Any = None
        self.alpha_: float = 0.0
        self.val_pr_stage1_: float = 0.0
        self.val_pr_stage2_: float = 0.0
        self.best_iteration_: int = 0

    def _to_logits(self, scores: np.ndarray, inputs_are_logits: bool) -> np.ndarray:
        arr = np.asarray(scores, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError("stage1 scores must be a 1-D array.")
        return arr if inputs_are_logits else _logit(arr, eps=self.config.eps)

    def _aug(self, X_lr: np.ndarray, stage1_logits: np.ndarray) -> np.ndarray:
        X = np.asarray(X_lr, dtype=np.float32)
        if X.ndim != 2 or X.shape[0] != len(stage1_logits):
            raise ValueError("X_lr must be 2-D with the same row count as stage1 scores.")
        return np.column_stack([X, stage1_logits.astype(np.float32)])

    def fit(
        self,
        X_lr_train: np.ndarray,
        y_train: np.ndarray,
        stage1_oof_scores: np.ndarray,
        X_lr_val: np.ndarray,
        y_val: np.ndarray,
        stage1_val_scores: np.ndarray,
        *,
        X_lr_cal: Optional[np.ndarray] = None,
        y_cal: Optional[np.ndarray] = None,
        stage1_cal_scores: Optional[np.ndarray] = None,
        inputs_are_logits: bool = False,
    ) -> LongRangeResidualStage:
        """Fit Stage-2 residual booster and tune shrinkage alpha_ strictly on validation."""
        cfg = self.config
        z_tr = self._to_logits(stage1_oof_scores, inputs_are_logits)
        z_va = self._to_logits(stage1_val_scores, inputs_are_logits)
        y_tr = np.asarray(y_train, dtype=np.int32)
        y_va = np.asarray(y_val, dtype=np.int32)

        if X_lr_cal is not None and y_cal is not None and stage1_cal_scores is not None:
            X_cal_in = X_lr_cal
            y_cal_in = np.asarray(y_cal, dtype=np.int32)
            z_cal = self._to_logits(stage1_cal_scores, inputs_are_logits)
        else:
            X_cal_in = X_lr_val
            y_cal_in = y_va
            z_cal = z_va

        self.val_pr_stage1_ = float(average_precision_score(y_cal_in, z_cal))
        self.val_pr_stage2_ = self.val_pr_stage1_
        self.alpha_ = 0.0
        self.best_iteration_ = 0
        self._booster = None

        if not cfg.enabled or X_lr_train.shape[1] == 0:
            self._fitted = True
            return self

        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "lightgbm is required for LongRangeResidualStage; install with "
                "pip install hybrid-fraud-intelligence[lightgbm]."
            ) from exc

        X_tr_aug = self._aug(X_lr_train, z_tr)
        X_va_aug = self._aug(X_lr_val, z_va)

        params = {
            "objective": "binary",
            "metric": "average_precision",
            "learning_rate": float(cfg.learning_rate),
            "num_leaves": int(cfg.num_leaves),
            "min_child_samples": int(cfg.min_child_samples),
            "subsample": float(cfg.subsample),
            "subsample_freq": 1,
            "colsample_bytree": float(cfg.colsample_bytree),
            "reg_alpha": float(cfg.reg_alpha),
            "reg_lambda": float(cfg.reg_lambda),
            "verbose": -1,
            "seed": int(cfg.random_state),
            "n_jobs": -1,
        }
        dtr = lgb.Dataset(X_tr_aug, label=y_tr, init_score=z_tr)
        dva = lgb.Dataset(X_va_aug, label=y_va, init_score=z_va, reference=dtr)
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=int(cfg.n_estimators),
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(int(cfg.early_stopping_rounds), verbose=False)],
        )
        self._booster = bst
        self.best_iteration_ = int(bst.best_iteration or cfg.n_estimators)

        delta_cal = bst.predict(
            self._aug(X_cal_in, z_cal),
            num_iteration=self.best_iteration_,
            raw_score=True,
        )
        best_a = 0.0
        best_pr = self.val_pr_stage1_
        for a in np.linspace(0.0, float(cfg.alpha_grid_max), int(cfg.alpha_grid_steps)):
            if a == 0.0:
                continue
            pr = float(average_precision_score(y_cal_in, z_cal + float(a) * delta_cal))
            if pr > best_pr:
                best_pr = pr
                best_a = float(a)

        if best_pr - self.val_pr_stage1_ >= float(cfg.min_val_pr_gain):
            self.alpha_ = best_a
            self.val_pr_stage2_ = best_pr
        else:
            self.alpha_ = 0.0
            self.val_pr_stage2_ = self.val_pr_stage1_

        self._fitted = True
        return self

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("LongRangeResidualStage must be fitted before scoring.")

    def predict_logit(
        self,
        X_lr: np.ndarray,
        stage1_scores: np.ndarray,
        *,
        inputs_are_logits: bool = False,
    ) -> np.ndarray:
        """Return refined Stage-2 logits (exact Stage-1 logits when disabled or alpha_ == 0)."""
        self._require_fitted()
        z1 = self._to_logits(stage1_scores, inputs_are_logits)
        if not self.config.enabled or self.alpha_ == 0.0 or self._booster is None:
            return z1.copy()
        delta = self._booster.predict(
            self._aug(X_lr, z1),
            num_iteration=self.best_iteration_,
            raw_score=True,
        )
        return z1 + self.alpha_ * np.asarray(delta, dtype=np.float64)

    def predict_proba(
        self,
        X_lr: np.ndarray,
        stage1_scores: np.ndarray,
        *,
        inputs_are_logits: bool = False,
    ) -> np.ndarray:
        """Return refined Stage-2 fraud probabilities in (0, 1)."""
        self._require_fitted()
        if not self.config.enabled or self.alpha_ == 0.0 or self._booster is None:
            arr = np.asarray(stage1_scores, dtype=np.float64)
            return _sigmoid(arr) if inputs_are_logits else arr.copy()
        return _sigmoid(
            self.predict_logit(X_lr, stage1_scores, inputs_are_logits=inputs_are_logits)
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "fitted": self._fitted,
            "alpha": self.alpha_,
            "val_pr_stage1": self.val_pr_stage1_,
            "val_pr_stage2": self.val_pr_stage2_,
            "best_iteration": self.best_iteration_,
        }


class LongRangeGuardedPipeline:
    """Sequential pipeline: Stage-1 Causal -> Stage-2 Long-Range Residual -> CalmPeriodGuard.

    Fits LongRangeResidualStage on out-of-fold causal logits and wires its refined
    probabilities as the calm-period base into CalmPeriodGuard alongside the K=20
    temporal GRU wave engine.
    """

    def __init__(
        self,
        long_range_config: Optional[LongRangeConfig] = None,
        guard_config: Optional[CalmGuardConfig] = None,
    ) -> None:
        self.stage2 = LongRangeResidualStage(long_range_config)
        self.guard = CalmPeriodGuard(guard_config)
        self._fitted: bool = False

    def fit(
        self,
        X_lr_train: np.ndarray,
        y_train: np.ndarray,
        stage1_oof_scores: np.ndarray,
        X_lr_val: np.ndarray,
        y_val: np.ndarray,
        stage1_val_scores: np.ndarray,
        gru_val_scores: np.ndarray,
        *,
        val_labeled_mask: Optional[np.ndarray] = None,
    ) -> LongRangeGuardedPipeline:
        """Fit Stage-2 residual layer and CalmPeriodGuard strictly on train/validation."""
        if val_labeled_mask is not None:
            m = np.asarray(val_labeled_mask, dtype=bool)
            self.stage2.fit(
                X_lr_train,
                y_train,
                stage1_oof_scores,
                X_lr_val[m],
                y_val[m],
                stage1_val_scores[m],
            )
            p_stage2_val = self.stage2.predict_proba(X_lr_val, stage1_val_scores)
            self.guard.fit(p_stage2_val, gru_val_scores, val_labeled_mask=m)
        else:
            self.stage2.fit(
                X_lr_train,
                y_train,
                stage1_oof_scores,
                X_lr_val,
                y_val,
                stage1_val_scores,
            )
            p_stage2_val = self.stage2.predict_proba(X_lr_val, stage1_val_scores)
            self.guard.fit(p_stage2_val, gru_val_scores)

        self._fitted = True
        return self

    def score(
        self,
        X_lr: np.ndarray,
        stage1_scores: np.ndarray,
        gru_scores: np.ndarray,
        *,
        return_details: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Score a chronological sequence through Stage-2 long-range residual + CalmPeriodGuard."""
        if not self._fitted:
            raise RuntimeError("LongRangeGuardedPipeline must be fitted before scoring.")
        p_stage2 = self.stage2.predict_proba(X_lr, stage1_scores)
        if return_details:
            s_gated, w, sig = self.guard.score(p_stage2, gru_scores, return_details=True)
            return s_gated, p_stage2, w, sig
        return self.guard.score(p_stage2, gru_scores)
