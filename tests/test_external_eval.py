"""Smoke test that the external-validation orchestrator runs without error."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from stroke.evaluation.metrics import _resolve_X, run_external


@pytest.fixture
def fake_processed(tmp_path: Path) -> Path:
    """Build a minimal processed_dir with one lowcost model + NHANES parquet."""
    proc = tmp_path / "processed"
    proc.mkdir()
    (proc / "models").mkdir()
    rng = np.random.default_rng(0)
    n = 300
    nhanes = pd.DataFrame({
        "stroke": (rng.random(n) < 0.05).astype(float),
        "age": rng.integers(20, 90, n).astype(float),
        "sex": rng.choice(["male", "female"], n),
        "race": rng.choice(["white", "black"], n),
        "bmi": rng.normal(28, 4, n),
        "hypertension": (rng.random(n) < 0.3).astype(float),
        "diabetes": (rng.random(n) < 0.1).astype(float),
        "smoking": rng.choice(["never", "former", "current"], n),
        "heavy_drink": (rng.random(n) < 0.1).astype(float),
        "phys_activity": (rng.random(n) < 0.6).astype(float),
        "education": rng.integers(1, 7, n).astype(float),
        "income": rng.integers(1, 12, n).astype(float),
        "gen_health": rng.integers(1, 6, n).astype(float),
    })
    nhanes.to_parquet(proc / "external_nhanes.parquet")

    # A trivial pipeline that has feature_names_in_ set
    from stroke.features.pipeline import build_pipeline
    X = nhanes.drop(columns=["stroke"])
    y = nhanes["stroke"].astype(int)
    pipe = build_pipeline("lowcost", "linear", "none",
                          estimator=LogisticRegression(max_iter=200),
                          config_dir=Path(__file__).resolve().parents[1] / "configs")
    pipe.fit(X, y)
    joblib.dump(pipe, proc / "models" / "lowcost__logistic_regression__none.joblib")
    (proc / "models" / "lowcost__logistic_regression__none.metrics.json").write_text(json.dumps({
        "tier": "lowcost", "model": "logistic_regression", "strategy": "none",
        "best_pr_auc_cv": 0.1,
    }))
    return proc


def test_run_external_emits_csv(fake_processed: Path, tmp_path: Path) -> None:
    out = tmp_path / "tables"
    csv = run_external(processed_dir=fake_processed, out_dir=out, n_bootstrap=30)
    assert csv.exists()
    df = pd.read_csv(csv)
    assert len(df) == 1
    assert "roc_auc" in df.columns
    assert "roc_auc_ci_low" in df.columns
