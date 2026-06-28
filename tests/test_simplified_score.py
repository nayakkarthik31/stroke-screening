"""Monotonicity and behaviour tests for the simplified screening score."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stroke.interpret.simplified_score import (
    apply_simplified_score, discretize, fit_simplified_score, sullivan_round,
)


def _toy(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(20, 90, n).astype(float),
        "bmi": rng.normal(28, 4, n),
        "sex": rng.choice(["male", "female"], n),
        "smoking": rng.choice(["never", "former", "current"], n),
        "hypertension": (rng.random(n) < 0.3).astype(float),
        "diabetes": (rng.random(n) < 0.1).astype(float),
        "heavy_drink": (rng.random(n) < 0.1).astype(float),
        "phys_activity": (rng.random(n) < 0.7).astype(float),
    })
    log_p = -3 + 0.05 * (df["age"] - 50) + 0.7 * df["hypertension"] + 0.5 * df["diabetes"]
    p = 1.0 / (1.0 + np.exp(-log_p))
    y = (rng.random(n) < p).astype(float)
    return df, y


def test_discretize_emits_indicator_columns() -> None:
    df, _ = _toy()
    out = discretize(df)
    # Age bands except the reference (<40)
    for label in ["40-49", "50-59", "60-69", "70-79", "80+"]:
        assert f"age_{label}" in out.columns
    # BMI bands except the reference (<25)
    for label in ["25-29.9", "30-34.9", "35+"]:
        assert f"bmi_{label}" in out.columns
    assert "hypertension" in out.columns
    assert "sex_male" in out.columns
    assert "smoking_current" in out.columns


def test_sullivan_round_smallest_nonzero_becomes_one() -> None:
    pts = sullivan_round({"a": 1.23, "b": 0.41, "c": -2.46, "d": 0.0})
    assert pts["b"] == 1
    assert pts["a"] == 3
    assert pts["c"] == -6
    assert pts["d"] == 0


def test_simplified_score_is_monotone_in_each_risk_factor() -> None:
    """Phase 8 'done when' criterion: monotonicity test passes."""
    df, y = _toy()
    card = fit_simplified_score(df, y)
    # Baseline patient
    base = pd.DataFrame([{
        "age": 35.0, "bmi": 22.0, "sex": "female", "smoking": "never",
        "hypertension": 0.0, "diabetes": 0.0, "heavy_drink": 0.0, "phys_activity": 1.0,
    }])
    base_score = int(apply_simplified_score(base, card).iloc[0])
    # Toggling each risk factor in the natural "more risk" direction must not
    # decrease the score.
    perturbations = [
        ("age", 85.0),
        ("bmi", 38.0),
        ("hypertension", 1.0),
        ("diabetes", 1.0),
        ("smoking", "current"),
        ("phys_activity", 0.0),
    ]
    for col, val in perturbations:
        perturbed = base.copy()
        perturbed[col] = val
        new_score = int(apply_simplified_score(perturbed, card).iloc[0])
        # We don't assert strict increase (coefficient could be zero after rounding),
        # only non-decrease relative to the "lowest-risk" baseline.
        assert new_score >= base_score, (
            f"score decreased when adding risk factor {col}={val}: "
            f"{base_score} -> {new_score}"
        )


def test_apply_simplified_score_is_deterministic() -> None:
    df, y = _toy()
    card = fit_simplified_score(df, y)
    s1 = apply_simplified_score(df, card)
    s2 = apply_simplified_score(df, card)
    pd.testing.assert_series_equal(s1, s2)
