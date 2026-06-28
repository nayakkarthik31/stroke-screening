"""Tests for stroke.evaluation.metrics."""

from __future__ import annotations

import numpy as np
import pytest

from stroke.evaluation.metrics import (
    calibration_in_the_large, continuous_nri, evaluate_model, idi,
    pr_auc_with_ci, roc_auc_with_ci, sensitivity_at_specificity,
)


def _synthetic(n: int = 1000, prev: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prev).astype(int)
    # Stronger signal for positives so ROC-AUC is well above 0.5
    score = rng.uniform(0, 0.5, n)
    score[y == 1] = rng.uniform(0.3, 1.0, int(y.sum()))
    return y, score


def test_roc_auc_with_ci_has_bracket() -> None:
    y, s = _synthetic()
    point, lo, hi = roc_auc_with_ci(y, s, n_resamples=200, rng_seed=1)
    assert 0.5 < lo <= point <= hi <= 1.0


def test_pr_auc_with_ci_above_prevalence() -> None:
    y, s = _synthetic(n=2000, prev=0.05, seed=2)
    point, lo, hi = pr_auc_with_ci(y, s, n_resamples=200, rng_seed=2)
    assert lo > 0.05 < point < 1.0
    assert lo <= point <= hi


def test_sensitivity_at_specificity_returns_valid_triple() -> None:
    y, s = _synthetic(n=1000, seed=3)
    sens, thr, achieved = sensitivity_at_specificity(y, s, 0.9)
    assert 0 <= sens <= 1
    assert 0 <= achieved <= 1
    assert achieved >= 0.9 - 1e-9  # may slightly miss due to discretization


def test_calibration_intercept_and_slope_keys() -> None:
    y, s = _synthetic(n=2000, seed=4)
    out = calibration_in_the_large(y, s)
    assert "calibration_intercept" in out and "calibration_slope" in out


def test_continuous_nri_zero_when_models_identical() -> None:
    y, s = _synthetic()
    out = continuous_nri(y, s, s.copy())
    assert abs(out["cNRI"]) < 1e-9


def test_idi_positive_when_new_model_separates_better() -> None:
    y, _ = _synthetic(n=2000, seed=5)
    # Baseline = uniform random; new = strong signal
    rng = np.random.default_rng(6)
    p_old = rng.uniform(0, 1, len(y))
    p_new = np.where(y == 1, rng.uniform(0.6, 1.0, len(y)),
                              rng.uniform(0.0, 0.4, len(y)))
    assert idi(y, p_old, p_new) > 0.1


def test_evaluate_model_returns_expected_keys() -> None:
    y, s = _synthetic()
    out = evaluate_model(y, s, n_bootstrap=100)
    for k in ("roc_auc", "roc_auc_ci_low", "roc_auc_ci_high",
              "pr_auc", "brier", "sens_at_90spec", "calibration_intercept"):
        assert k in out, f"missing key {k}"
