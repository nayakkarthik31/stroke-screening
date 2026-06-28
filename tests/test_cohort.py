"""Tests for stroke.data.cohort."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stroke.data import cohort


@pytest.fixture
def cohort_cfg() -> dict:
    return {
        "inclusion": {"min_age": 18},
        "exclusion": {"drop_missing_outcome": True, "drop_pregnancy": True},
        "primary_prevention": {"drop_prior_mi": True, "drop_prior_chd": True},
    }


def _toy_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "age": rng.integers(10, 90, size=n).astype(float),
        "stroke": np.where(rng.random(n) < 0.97,
                           (rng.random(n) < 0.05).astype(float),
                           np.nan),
        "prior_mi": (rng.random(n) < 0.05).astype(float),
        "prior_chd": (rng.random(n) < 0.05).astype(float),
        "pregnancy": np.where(rng.random(n) < 0.9, np.nan,
                              (rng.random(n) < 0.5).astype(float)),
    })


def test_build_cohort_drops_minors(cohort_cfg: dict) -> None:
    df = _toy_df()
    out, flow = cohort.build_cohort(df, "TOY", cohort_cfg)
    assert (out["age"] >= 18).all()
    assert flow[0].label.endswith("harmonized rows")
    assert flow[1].label == "keep age ≥ 18"


def test_build_cohort_drops_missing_outcome(cohort_cfg: dict) -> None:
    df = _toy_df()
    out, _ = cohort.build_cohort(df, "TOY", cohort_cfg)
    assert out["stroke"].notna().all()


def test_build_cohort_excludes_prior_mi_and_chd(cohort_cfg: dict) -> None:
    df = _toy_df()
    out, _ = cohort.build_cohort(df, "TOY", cohort_cfg)
    assert not (out["prior_mi"] == 1).any()
    assert not (out["prior_chd"] == 1).any()


def test_build_cohort_excludes_pregnancy(cohort_cfg: dict) -> None:
    df = _toy_df()
    out, _ = cohort.build_cohort(df, "TOY", cohort_cfg)
    assert not (out["pregnancy"] == 1).any()


def test_flow_records_drops_correctly(cohort_cfg: dict) -> None:
    df = _toy_df()
    out, flow = cohort.build_cohort(df, "TOY", cohort_cfg)
    # Each step's n_out matches the next step's n_in
    for i in range(len(flow) - 1):
        assert flow[i].n_out == flow[i + 1].n_in
    # Final n_out matches the returned dataframe
    assert flow[-1].n_out == len(out)


def test_stratified_split_is_deterministic(cohort_cfg: dict) -> None:
    df = _toy_df(n=500, seed=1).dropna(subset=["stroke"]).reset_index(drop=True)
    a_train, a_test = cohort.stratified_split(df, test_size=0.2, seed=2026, stratify_by="stroke")
    b_train, b_test = cohort.stratified_split(df, test_size=0.2, seed=2026, stratify_by="stroke")
    pd.testing.assert_frame_equal(a_train, b_train)
    pd.testing.assert_frame_equal(a_test, b_test)


def test_stratified_split_preserves_prevalence(cohort_cfg: dict) -> None:
    df = _toy_df(n=2000, seed=2).dropna(subset=["stroke"]).reset_index(drop=True)
    overall = df["stroke"].mean()
    train, test = cohort.stratified_split(df, test_size=0.2, seed=2026, stratify_by="stroke")
    assert abs(train["stroke"].mean() - overall) < 0.01
    assert abs(test["stroke"].mean() - overall) < 0.01


def test_train_and_test_have_no_overlap(cohort_cfg: dict) -> None:
    df = _toy_df(n=500, seed=3).dropna(subset=["stroke"]).reset_index(drop=True)
    df["row_id"] = range(len(df))
    train, test = cohort.stratified_split(df, test_size=0.2, seed=2026, stratify_by="stroke")
    assert set(train["row_id"]).isdisjoint(set(test["row_id"]))
    assert len(train) + len(test) == len(df)
