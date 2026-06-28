"""Tests for stroke.models.trees factory functions."""

from __future__ import annotations

from pathlib import Path

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from stroke.models.trees import (get_estimator, get_search_space,
                                  model_family_for)

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = REPO_ROOT / "configs" / "models.yaml"


def test_model_family_routes_correctly() -> None:
    assert model_family_for("logistic_regression") == "linear"
    assert model_family_for("random_forest") == "tree"
    assert model_family_for("xgboost") == "tree"


def test_get_estimator_logistic_regression() -> None:
    est = get_estimator("logistic_regression", CFG, seed=2026)
    assert isinstance(est, LogisticRegression)
    # solver and max_iter come from fixed_params in models.yaml
    params = est.get_params()
    assert params["solver"] == "saga"
    assert params["max_iter"] == 2000


def test_get_estimator_random_forest() -> None:
    est = get_estimator("random_forest", CFG, seed=2026)
    assert isinstance(est, RandomForestClassifier)
    assert est.get_params()["n_jobs"] == -1
    assert est.get_params()["random_state"] == 2026


def test_get_estimator_xgboost_sets_scale_pos_weight() -> None:
    from xgboost import XGBClassifier
    est = get_estimator("xgboost", CFG, prevalence=0.03, seed=2026)
    assert isinstance(est, XGBClassifier)
    # scale_pos_weight should be (1-p)/p = 32.33 at prevalence 0.03
    assert abs(est.get_params()["scale_pos_weight"] - (0.97 / 0.03)) < 0.01


def test_get_estimator_unknown_raises() -> None:
    with pytest.raises(KeyError):
        get_estimator("bogus_model", CFG)


def test_get_search_space_keys_have_clf_prefix() -> None:
    sp = get_search_space("logistic_regression", CFG)
    assert all(k.startswith("clf__") for k in sp)
    assert "clf__C" in sp
    assert "clf__penalty" in sp


def test_get_search_space_choice_is_list() -> None:
    sp = get_search_space("logistic_regression", CFG)
    # penalty is a 'choice' type and should resolve to a plain list
    assert isinstance(sp["clf__penalty"], list)
    assert set(sp["clf__penalty"]) == {"l1", "l2"}


def test_get_search_space_int_distribution_samples_integers() -> None:
    sp = get_search_space("random_forest", CFG)
    # n_estimators is a randint
    s = sp["clf__n_estimators"]
    drawn = s.rvs(size=20, random_state=0)
    assert all(int(x) == x for x in drawn)
    assert all(200 <= x <= 800 for x in drawn)
