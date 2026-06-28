"""Tests for FraminghamStrokeScore.

The worked-example test (`test_worked_example_matches_published`) is XFAIL until
verified coefficients are loaded into `configs/framingham_coefficients.yaml`.
The structural and monotonicity tests apply now and verify the algorithm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stroke.models.baselines import FraminghamStrokeScore

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = REPO_ROOT / "configs" / "framingham_coefficients.yaml"


def _row(**overrides) -> dict:
    base = {
        "age": 60.0, "sex": "male",
        "hypertension": 0.0, "diabetes": 0.0,
        "smoking": "never", "prior_chd": 0.0, "prior_mi": 0.0,
    }
    base.update(overrides)
    return base


def test_predict_proba_returns_valid_probabilities() -> None:
    model = FraminghamStrokeScore(CFG).fit(pd.DataFrame([_row()]))
    p = model.predict_proba(pd.DataFrame([_row()]))
    assert p.shape == (1, 2)
    assert 0.0 <= p[0, 1] <= 1.0


def test_monotonic_in_age() -> None:
    model = FraminghamStrokeScore(CFG).fit(pd.DataFrame([_row()]))
    ages = [50, 55, 60, 65, 70, 75, 80]
    probs = [model.predict_proba(pd.DataFrame([_row(age=a)]))[0, 1] for a in ages]
    assert all(probs[i] < probs[i + 1] for i in range(len(probs) - 1))


def test_monotonic_in_risk_factor_count() -> None:
    model = FraminghamStrokeScore(CFG).fit(pd.DataFrame([_row()]))
    p_none = model.predict_proba(pd.DataFrame([_row()]))[0, 1]
    p_htn = model.predict_proba(pd.DataFrame([_row(hypertension=1.0)]))[0, 1]
    p_htn_dm = model.predict_proba(pd.DataFrame([_row(hypertension=1.0, diabetes=1.0)]))[0, 1]
    p_htn_dm_smk = model.predict_proba(pd.DataFrame([_row(hypertension=1.0, diabetes=1.0,
                                                           smoking="current")]))[0, 1]
    assert p_none < p_htn < p_htn_dm < p_htn_dm_smk


def test_sex_specific_coefficients_load() -> None:
    model = FraminghamStrokeScore(CFG).fit(pd.DataFrame([_row()]))
    assert "coefficients" in model.male_
    assert "coefficients" in model.female_
    assert set(model.male_["coefficients"].keys()) == set(model.female_["coefficients"].keys())


def test_unverified_flag_is_propagated() -> None:
    model = FraminghamStrokeScore(CFG, version="wolf_1991").fit(pd.DataFrame([_row()]))
    assert model.is_verified is False, (
        "wolf_1991 block in framingham_coefficients.yaml must be marked verified=True "
        "before claiming Phase 4 done"
    )


@pytest.mark.xfail(reason="awaiting verified Wolf 1991 / Dufouil 2017 coefficients", strict=False)
def test_worked_example_matches_published() -> None:
    """Worked example from Wolf 1991 paper (to be filled in once coefficients verified)."""
    # Placeholder: a 70-year-old male, SBP ~ 130, no antihypertensive, smoker, no diabetes,
    # no prior CVD, no AF, no LVH should match the published 10-year probability to ≤ 0.5pp.
    # Plug in the actual published probability when coefficients are verified.
    published_probability_10y = 0.0  # PLACEHOLDER — fill from Wolf 1991 Table 3 worked example
    model = FraminghamStrokeScore(CFG).fit(pd.DataFrame([_row()]))
    p = model.predict_proba(pd.DataFrame([_row(
        age=70.0, sex="male", hypertension=0.0, smoking="current"
    )]))[0, 1]
    assert abs(p - published_probability_10y) <= 0.005
