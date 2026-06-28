"""Training loop: cross-validated hyperparameter search per (tier × model × strategy)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from stroke.config import load_yaml
from stroke.features.pipeline import build_pipeline, get_feature_list
from stroke.models.trees import get_estimator, get_search_space, model_family_for

log = logging.getLogger(__name__)


def _load_train(processed_dir: Path, tier: str, sample_n: int | None) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Pick the right development cohort per tier.

    Per pre_analysis_plan.md §10: lowcost trains on BRFSS (train.parquet); labs
    trains on NHANES (external_nhanes.parquet) because BRFSS has no lab variables.
    Labs tier uses 5-fold CV on the whole NHANES cohort with no held-out test —
    a sample-size-driven choice documented in decision log D25.
    """
    if tier == "labs":
        train_path = processed_dir / "external_nhanes.parquet"
        cohort_label = "NHANES"
    else:
        train_path = processed_dir / "train.parquet"
        cohort_label = "BRFSS train"
    if not train_path.exists():
        raise FileNotFoundError(f"missing {train_path}; run `stroke cohort` first")
    train = pd.read_parquet(train_path)
    log.info("loaded %s (%s) -> %d rows", train_path.name, cohort_label, len(train))
    if sample_n is not None and sample_n < len(train):
        train = train.sample(n=sample_n, random_state=2026).reset_index(drop=True)
    features = get_feature_list(tier, Path(__file__).resolve().parents[3] / "configs")
    available = [f for f in features if f in train.columns]
    missing = sorted(set(features) - set(available))
    if missing:
        log.warning("tier %r missing %d features from training data: %s", tier, len(missing), missing)
    # Drop rows with missing outcome.
    keep = train["stroke"].notna()
    X = train.loc[keep, available].copy()
    y = train.loc[keep, "stroke"].astype(int)
    # Drop all-NaN columns. NHANES cycle L lacks HUQ_L (gen_health) and PAQ-with-coverage
    # (phys_activity); silent imputer-dropping breaks SMOTE-NC positional indices.
    all_nan = [c for c in X.columns if X[c].isna().all()]
    if all_nan:
        log.warning("tier %r dropping all-NaN columns: %s", tier, all_nan)
        X = X.drop(columns=all_nan)
        available = [f for f in available if f not in all_nan]
    return X, y, available


def train_one(
    tier: str,
    model_name: str,
    strategy: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config_dir: Path,
    n_iter: int | None = None,
    cv: int | None = None,
    seed: int = 2026,
    mlflow_experiment: str = "stroke-screening-phase6",
    n_jobs: int = -1,
    verbose: int = 0,
) -> tuple[object, dict]:
    """Train one (tier × model × strategy) configuration with MLflow logging."""
    cfg = load_yaml(config_dir / "models.yaml")
    n_iter = n_iter if n_iter is not None else int(cfg["n_iter_search"])
    cv = cv if cv is not None else int(cfg["cv_folds"])

    prevalence = float(y_train.mean())
    estimator = get_estimator(model_name, config_dir / "models.yaml", prevalence=prevalence, seed=seed)
    pipe = build_pipeline(
        tier=tier,
        model_family=model_family_for(model_name),
        strategy=strategy,
        estimator=estimator,
        config_dir=config_dir,
        features_override=list(X_train.columns),
    )
    search_space = get_search_space(model_name, config_dir / "models.yaml")
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=search_space,
        n_iter=n_iter,
        scoring="average_precision",   # PR-AUC per pre_analysis_plan.md §11
        cv=skf,
        n_jobs=n_jobs,
        random_state=seed,
        refit=True,
        verbose=verbose,
        return_train_score=False,
    )

    mlflow.set_experiment(mlflow_experiment)
    run_name = f"{tier}__{model_name}__{strategy}"
    log.info("training %s ...", run_name)
    t0 = time.time()
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "tier": tier, "model": model_name, "strategy": strategy,
            "n_iter": n_iter, "cv_folds": cv, "seed": seed,
            "train_n": int(len(X_train)),
            "train_prevalence": prevalence,
        })
        search.fit(X_train, y_train)
        elapsed = time.time() - t0
        mlflow.log_metric("best_pr_auc_cv", float(search.best_score_))
        mlflow.log_metric("elapsed_seconds", elapsed)
        for k, v in search.best_params_.items():
            mlflow.log_param(f"best_{k}", v)
    log.info("%s done in %.1fs; best PR-AUC=%.4f", run_name, elapsed, search.best_score_)

    import sklearn as _sklearn
    import sys as _sys
    metrics = {
        "tier": tier, "model": model_name, "strategy": strategy,
        "best_pr_auc_cv": float(search.best_score_),
        "best_params": {k: (str(v) if not isinstance(v, (int, float, str, bool)) else v)
                        for k, v in search.best_params_.items()},
        "n_train": int(len(X_train)),
        "n_positives_train": int(y_train.sum()),
        "train_prevalence": prevalence,
        "n_iter": int(n_iter),
        "cv_folds": int(cv),
        "seed": int(seed),
        "elapsed_seconds": float(elapsed),
        "tool_versions": {
            "python": ".".join(map(str, _sys.version_info[:3])),
            "sklearn": _sklearn.__version__,
            "pandas": pd.__version__,
        },
    }
    return search.best_estimator_, metrics


def _persist(best, metrics: dict, processed_dir: Path) -> Path:
    out_dir = processed_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{metrics['tier']}__{metrics['model']}__{metrics['strategy']}"
    pkl_path = out_dir / f"{stem}.joblib"
    json_path = out_dir / f"{stem}.metrics.json"
    joblib.dump(best, pkl_path)
    json_path.write_text(json.dumps(metrics, indent=2, default=str))
    return pkl_path


def run(
    processed_dir: Path,
    config_dir: Path,
    tier: str = "lowcost",
    strategy: str = "none",
    model: str = "logistic_regression",
    n_iter: int | None = None,
    sample_n: int | None = None,
) -> Path:
    """Train one configuration via the CLI. Returns the persisted model path."""
    X, y, _ = _load_train(processed_dir, tier, sample_n)
    best, metrics = train_one(tier, model, strategy, X, y, config_dir, n_iter=n_iter)
    pkl_path = _persist(best, metrics, processed_dir)
    log.info("persisted %s (best PR-AUC=%.4f)", pkl_path, metrics["best_pr_auc_cv"])
    return pkl_path


def run_sweep(
    processed_dir: Path,
    config_dir: Path,
    tiers: list[str] | None = None,
    strategies: list[str] | None = None,
    models: list[str] | None = None,
    n_iter: int | None = None,
    sample_n: int | None = None,
) -> list[dict]:
    """Run the full (tier × model × strategy) grid; return list of metrics dicts."""
    cfg = load_yaml(config_dir / "models.yaml")
    tiers = tiers or ["lowcost", "labs"]
    strategies = strategies or list(cfg["imbalance_strategies"])
    models = models or list(cfg["models"].keys())

    all_metrics: list[dict] = []
    for tier in tiers:
        for model in models:
            for strategy in strategies:
                try:
                    X, y, _ = _load_train(processed_dir, tier, sample_n)
                    if not len(X.columns):
                        log.warning("skip %s %s %s: no usable features", tier, model, strategy)
                        continue
                    best, metrics = train_one(tier, model, strategy, X, y, config_dir, n_iter=n_iter)
                    _persist(best, metrics, processed_dir)
                    all_metrics.append(metrics)
                except Exception as e:
                    log.error("FAIL %s %s %s: %s", tier, model, strategy, e)
                    all_metrics.append({
                        "tier": tier, "model": model, "strategy": strategy,
                        "error": str(e)[:200],
                    })
    summary_path = processed_dir / "models" / "sweep_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(all_metrics, indent=2, default=str))
    log.info("sweep summary: %s", summary_path)
    return all_metrics
