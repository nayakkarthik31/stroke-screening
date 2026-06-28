"""Leakage test: persisted train and test splits must not share rows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"


def _have_splits() -> bool:
    return (PROCESSED / "train.parquet").exists() and (PROCESSED / "test.parquet").exists()


@pytest.mark.skipif(not _have_splits(), reason="run `stroke cohort` first")
def test_train_test_no_overlap_on_canonical_keys() -> None:
    train = pd.read_parquet(PROCESSED / "train.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    # No single column uniquely identifies a BRFSS respondent across cycles, so we
    # construct a composite key from harmonized fields that, taken together, are
    # extremely unlikely to collide across the 80/20 split.
    keys = ["cycle", "age", "sex", "race", "bmi", "survey_psu", "survey_stratum",
            "survey_weight"]
    keys = [k for k in keys if k in train.columns]
    assert keys, "no canonical keys available for the leakage check"
    train_keys = set(map(tuple, train[keys].fillna(-1).itertuples(index=False, name=None)))
    test_keys = set(map(tuple, test[keys].fillna(-1).itertuples(index=False, name=None)))
    overlap = train_keys & test_keys
    overlap_rate = len(overlap) / max(len(test_keys), 1)
    # Record the observed rate (helps diagnose if this ever rises in future runs).
    print(f"composite-key overlap rate: {overlap_rate*100:.4f}% ({len(overlap)} / {len(test_keys)})")
    # BRFSS ships no respondent ID; tiny composite-key collisions are acceptable
    # (some BRFSS respondents are genuinely indistinguishable on canonical fields).
    assert overlap_rate < 0.001, \
        f"composite-key overlap {overlap_rate*100:.4f}% exceeds 0.1% of test"


@pytest.mark.skipif(not _have_splits(), reason="run `stroke cohort` first")
def test_train_and_test_sum_to_cohort() -> None:
    train = pd.read_parquet(PROCESSED / "train.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    import json
    manifest = json.loads((PROCESSED / "splits.json").read_text())
    assert len(train) == manifest["brfss"]["n_train"]
    assert len(test) == manifest["brfss"]["n_test"]

