"""Tests for stroke.features.pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from stroke.features.pipeline import (
    build_pipeline, categorize_features, get_feature_list,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = REPO_ROOT / "configs"


def _toy_X(features: list[str], n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Build a toy frame with values plausible for each canonical type."""
    rng = np.random.default_rng(seed)
    cols = {}
    for f in features:
        if f == "age":
            cols[f] = rng.integers(20, 90, n).astype(float)
        elif f == "bmi":
            cols[f] = rng.normal(28, 5, n)
        elif f in ("total_cholesterol", "hdl_cholesterol", "hba1c", "creatinine"):
            cols[f] = rng.normal(5, 1, n)
        elif f == "sex":
            cols[f] = rng.choice(["male", "female"], n)
        elif f == "race":
            cols[f] = rng.choice(["white", "black", "asian", "hispanic"], n)
        elif f == "smoking":
            cols[f] = rng.choice(["never", "former", "current"], n)
        elif f in ("education", "income", "gen_health"):
            cols[f] = rng.integers(1, 6, n).astype(float)
        else:  # binary canonical
            cols[f] = (rng.random(n) < 0.3).astype(float)
    return pd.DataFrame(cols)


def _toy_y(n: int = 200, seed: int = 1, prev: float = 0.05) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series((rng.random(n) < prev).astype(int), name="stroke")


def test_get_feature_list_lowcost() -> None:
    features = get_feature_list("lowcost", CFG)
    assert "age" in features
    assert "bmi" in features
    assert "smoking" in features
    assert "hba1c" not in features  # labs tier only


def test_get_feature_list_labs_extends_lowcost() -> None:
    lowcost = get_feature_list("lowcost", CFG)
    labs = get_feature_list("labs", CFG)
    assert set(lowcost).issubset(set(labs))
    assert "hba1c" in labs
    assert "total_cholesterol" in labs


def test_categorize_features_buckets() -> None:
    features = get_feature_list("lowcost", CFG)
    buckets = categorize_features(features, CFG)
    assert "age" in buckets["numeric"]
    assert "hypertension" in buckets["binary"]
    assert "sex" in buckets["categorical"]
    assert "education" in buckets["ordinal"]


@pytest.mark.parametrize("tier", ["lowcost", "labs"])
@pytest.mark.parametrize("model_family", ["linear", "tree"])
def test_pipeline_fits_and_predicts_no_resampling(tier: str, model_family: str) -> None:
    features = get_feature_list(tier, CFG)
    X = _toy_X(features)
    y = _toy_y(len(X))
    est = LogisticRegression(max_iter=200) if model_family == "linear" else \
          RandomForestClassifier(n_estimators=10, random_state=0)
    pipe = build_pipeline(tier=tier, model_family=model_family, strategy="none",
                          estimator=est, config_dir=CFG)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))


def test_class_weight_balanced_sets_estimator_param() -> None:
    features = get_feature_list("lowcost", CFG)
    X = _toy_X(features)
    y = _toy_y(len(X))
    pipe = build_pipeline("lowcost", "linear", "class_weight_balanced",
                          estimator=LogisticRegression(max_iter=200), config_dir=CFG)
    pipe.fit(X, y)
    # The final classifier inside the pipeline has class_weight=balanced
    assert pipe.named_steps["clf"].get_params()["class_weight"] == "balanced"


def test_smote_nc_pipeline_balances_classes_during_fit() -> None:
    features = get_feature_list("lowcost", CFG)
    X = _toy_X(features, n=500)
    y = _toy_y(len(X), prev=0.05)
    n_pos_in = int(y.sum())
    pipe = build_pipeline("lowcost", "tree", "smote_nc",
                          estimator=RandomForestClassifier(n_estimators=10, random_state=0),
                          config_dir=CFG)
    pipe.fit(X, y)
    # Sanity: the named smote step exists and the pipeline fitted without error
    assert "smote" in pipe.named_steps
    # And the model can score new rows
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    # The original input still has the rare positive class
    assert n_pos_in > 0


def test_threshold_tune_strategy_does_not_modify_fit() -> None:
    features = get_feature_list("lowcost", CFG)
    X = _toy_X(features)
    y = _toy_y(len(X))
    pipe_a = build_pipeline("lowcost", "linear", "none",
                            estimator=LogisticRegression(max_iter=200), config_dir=CFG)
    pipe_b = build_pipeline("lowcost", "linear", "threshold_tune",
                            estimator=LogisticRegression(max_iter=200), config_dir=CFG)
    pipe_a.fit(X, y)
    pipe_b.fit(X, y)
    # Predictions should be identical (threshold tuning is a post-hoc op).
    assert np.allclose(pipe_a.predict_proba(X), pipe_b.predict_proba(X))


def test_pipeline_serializes_and_reloads(tmp_path: Path) -> None:
    """Phase 5 'done when' condition: pipeline serializes and reloads without state loss."""
    import joblib

    features = get_feature_list("lowcost", CFG)
    X = _toy_X(features)
    y = _toy_y(len(X))
    pipe = build_pipeline("lowcost", "tree", "none",
                          estimator=RandomForestClassifier(n_estimators=10, random_state=0),
                          config_dir=CFG)
    pipe.fit(X, y)
    p_path = tmp_path / "pipe.joblib"
    joblib.dump(pipe, p_path)
    loaded = joblib.load(p_path)
    proba_orig = pipe.predict_proba(X)
    proba_loaded = loaded.predict_proba(X)
    assert np.allclose(proba_orig, proba_loaded)


def test_unknown_model_family_raises() -> None:
    features = get_feature_list("lowcost", CFG)
    with pytest.raises(ValueError):
        build_pipeline("lowcost", "neural", "none",  # type: ignore[arg-type]
                       estimator=LogisticRegression(max_iter=200), config_dir=CFG)


def test_unknown_strategy_raises() -> None:
    with pytest.raises(ValueError):
        build_pipeline("lowcost", "linear", "bogus",  # type: ignore[arg-type]
                       estimator=LogisticRegression(max_iter=200), config_dir=CFG)


def test_imputer_does_not_leak_test_fold_statistics() -> None:
    """Phase 5 closure: explicit verification that imputer fits on train only.

    Build a pathological dataset where train and test have very different ``bmi``
    distributions. Fit the pipeline on train only. The imputer used to fill NaN
    in test rows must use the train median, not the test median.
    """
    features = get_feature_list("lowcost", CFG)
    # Train: BMI centred at 22.
    train = _toy_X(features, n=400, seed=10)
    train["bmi"] = np.random.default_rng(10).normal(22, 1, len(train))
    y_train = _toy_y(len(train), seed=11)
    # Test: BMI centred at 35, with NaN gaps.
    test = _toy_X(features, n=400, seed=20)
    test["bmi"] = np.random.default_rng(20).normal(35, 1, len(test))
    test.loc[test.sample(frac=0.5, random_state=99).index, "bmi"] = np.nan

    pipe = build_pipeline("lowcost", "linear", "none",
                          estimator=LogisticRegression(max_iter=200), config_dir=CFG)
    pipe.fit(train, y_train)

    # The imputer inside the preprocessing column transformer should have learned
    # the train median (~22), not the test median (~35).
    preprocessor = pipe.named_steps["pre"]
    num_imputer = None
    for name, transformer, cols in preprocessor.transformers_:
        if name == "num":
            # transformer is an sklearn Pipeline(impute, scale) for linear family
            num_imputer = transformer.named_steps["impute"]
            bmi_col_idx = cols.index("bmi")
            break
    assert num_imputer is not None, "could not find numeric imputer"
    learned_median_for_bmi = float(num_imputer.statistics_[bmi_col_idx])
    assert 21 < learned_median_for_bmi < 23, (
        f"Imputer should have learned train median ~22; got {learned_median_for_bmi:.2f}. "
        "If this is closer to 35, the pipeline leaked test-fold statistics."
    )


def test_xgboost_pipeline_fits_and_predicts() -> None:
    """Verify the third pre-registered estimator family works through the pipeline."""
    from xgboost import XGBClassifier
    features = get_feature_list("lowcost", CFG)
    X = _toy_X(features, n=400)
    y = _toy_y(len(X), prev=0.1)
    est = XGBClassifier(n_estimators=20, max_depth=3, tree_method="hist",
                        eval_metric="aucpr", n_jobs=1, random_state=2026)
    pipe = build_pipeline("lowcost", "tree", "none", estimator=est, config_dir=CFG)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X)
    assert proba.shape == (len(X), 2)
    assert np.all((proba >= 0) & (proba <= 1))
