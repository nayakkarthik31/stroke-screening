"""End-to-end test of stroke.models.train on a synthetic frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from stroke.models.train import train_one

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = REPO_ROOT / "configs"


def _toy_features(n: int = 800, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "age": rng.integers(20, 90, n).astype(float),
        "sex": rng.choice(["male", "female"], n),
        "race": rng.choice(["white", "black", "asian", "hispanic"], n),
        "bmi": rng.normal(28, 5, n),
        "hypertension": (rng.random(n) < 0.3).astype(float),
        "diabetes": (rng.random(n) < 0.1).astype(float),
        "smoking": rng.choice(["never", "former", "current"], n),
        "heavy_drink": (rng.random(n) < 0.1).astype(float),
        "phys_activity": (rng.random(n) < 0.7).astype(float),
        "education": rng.integers(1, 7, n).astype(float),
        "income": rng.integers(1, 12, n).astype(float),
        "gen_health": rng.integers(1, 6, n).astype(float),
    })
    # Synthetic stroke: rare, weakly age-correlated
    log_p = -4.0 + 0.05 * (X["age"] - 50) + 0.7 * X["hypertension"] + 0.5 * X["diabetes"]
    p = 1.0 / (1.0 + np.exp(-log_p))
    y = pd.Series((rng.random(n) < p).astype(int), name="stroke")
    return X, y


def test_train_one_end_to_end_lr_lowcost_none(tmp_path: Path) -> None:
    X, y = _toy_features(n=1000)
    best, metrics = train_one(
        tier="lowcost", model_name="logistic_regression", strategy="none",
        X_train=X, y_train=y, config_dir=CFG,
        n_iter=2, cv=3,
        mlflow_experiment="pytest-train-one",
    )
    assert "best_pr_auc_cv" in metrics
    assert 0 < metrics["best_pr_auc_cv"] < 1
    assert metrics["n_positives_train"] == int(y.sum())
    assert "tool_versions" in metrics


def test_train_one_with_smote_nc_runs_without_error(tmp_path: Path) -> None:
    X, y = _toy_features(n=1000, seed=42)
    best, metrics = train_one(
        tier="lowcost", model_name="random_forest", strategy="smote_nc",
        X_train=X, y_train=y, config_dir=CFG,
        n_iter=2, cv=3,
        mlflow_experiment="pytest-train-one",
    )
    assert metrics["best_pr_auc_cv"] >= 0
