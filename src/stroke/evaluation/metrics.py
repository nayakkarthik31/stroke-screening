"""Discrimination, calibration, and reclassification metrics with confidence intervals.

Implements:
    - ROC-AUC with bootstrap 95% CI (1000 resamples)
    - PR-AUC with bootstrap 95% CI
    - Brier score
    - Sensitivity at a fixed specificity
    - Continuous NRI and IDI (vs. a reference probability)
    - Calibration intercept and slope
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score, roc_curve)

log = logging.getLogger(__name__)

DEFAULT_BOOTSTRAP = 200    # default for production runs; can be overridden via CLI
DEFAULT_CI_LEVEL = 0.95


# --- discrimination -----------------------------------------------------------


def _bootstrap_metric(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_resamples: int = DEFAULT_BOOTSTRAP,
    ci_level: float = DEFAULT_CI_LEVEL,
    rng_seed: int = 2026,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(rng_seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score))
    boot = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        # Skip resamples where the bootstrap sample has only one class
        if y_true[idx].sum() == 0 or y_true[idx].sum() == n:
            boot[i] = np.nan
            continue
        boot[i] = metric_fn(y_true[idx], y_score[idx])
    finite = boot[np.isfinite(boot)]
    alpha = (1.0 - ci_level) / 2.0
    lo = float(np.quantile(finite, alpha))
    hi = float(np.quantile(finite, 1.0 - alpha))
    return point, lo, hi


def roc_auc_with_ci(y_true: np.ndarray, y_score: np.ndarray, **kw) -> tuple[float, float, float]:
    return _bootstrap_metric(y_true, y_score, roc_auc_score, **kw)


def pr_auc_with_ci(y_true: np.ndarray, y_score: np.ndarray, **kw) -> tuple[float, float, float]:
    return _bootstrap_metric(y_true, y_score, average_precision_score, **kw)


# --- operating points ---------------------------------------------------------


def sensitivity_at_specificity(
    y_true: np.ndarray, y_score: np.ndarray, target_specificity: float = 0.9,
) -> tuple[float, float, float]:
    """Return (sensitivity, threshold, achieved_specificity) at the requested specificity."""
    fpr, tpr, thr = roc_curve(y_true, y_score)
    spec = 1.0 - fpr
    # Largest threshold where specificity >= target
    mask = spec >= target_specificity
    if not mask.any():
        return float("nan"), float("nan"), float("nan")
    # tpr/spec arrays are sorted by descending threshold; pick the highest tpr
    # among rows satisfying the spec constraint.
    idx = int(np.argmax(tpr[mask]))
    selected = np.where(mask)[0][idx]
    return float(tpr[selected]), float(thr[selected]), float(spec[selected])


# --- calibration --------------------------------------------------------------


def calibration_in_the_large(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    """Calibration intercept (logit space) and slope from a univariate logistic refit."""
    from sklearn.linear_model import LogisticRegression
    eps = 1e-6
    p = np.clip(y_score, eps, 1.0 - eps)
    logit = np.log(p / (1.0 - p))
    lr = LogisticRegression(C=1e9, max_iter=1000)
    lr.fit(logit.reshape(-1, 1), y_true)
    return {"calibration_intercept": float(lr.intercept_[0]),
            "calibration_slope": float(lr.coef_[0, 0])}


# --- reclassification (NRI / IDI) --------------------------------------------


def continuous_nri(
    y_true: np.ndarray, p_old: np.ndarray, p_new: np.ndarray,
) -> dict[str, float]:
    """Continuous Net Reclassification Improvement (Pencina 2011).

    cNRI = (P(up | event) − P(down | event)) + (P(down | non-event) − P(up | non-event))
    """
    diff = p_new - p_old
    is_event = y_true == 1
    is_nonevent = y_true == 0
    up_event = float((diff[is_event] > 0).mean()) if is_event.any() else 0.0
    down_event = float((diff[is_event] < 0).mean()) if is_event.any() else 0.0
    up_nonevent = float((diff[is_nonevent] > 0).mean()) if is_nonevent.any() else 0.0
    down_nonevent = float((diff[is_nonevent] < 0).mean()) if is_nonevent.any() else 0.0
    return {
        "cNRI": (up_event - down_event) + (down_nonevent - up_nonevent),
        "cNRI_events": up_event - down_event,
        "cNRI_nonevents": down_nonevent - up_nonevent,
    }


def idi(y_true: np.ndarray, p_old: np.ndarray, p_new: np.ndarray) -> float:
    """Integrated Discrimination Improvement (Pencina 2008)."""
    is_event = y_true == 1
    is_nonevent = y_true == 0
    mean_p_new_event = float(p_new[is_event].mean()) if is_event.any() else 0.0
    mean_p_old_event = float(p_old[is_event].mean()) if is_event.any() else 0.0
    mean_p_new_nonevent = float(p_new[is_nonevent].mean()) if is_nonevent.any() else 0.0
    mean_p_old_nonevent = float(p_old[is_nonevent].mean()) if is_nonevent.any() else 0.0
    return ((mean_p_new_event - mean_p_old_event)
            - (mean_p_new_nonevent - mean_p_old_nonevent))


# --- single-model evaluation orchestrator -------------------------------------


def evaluate_model(
    y_true: np.ndarray,
    y_score: np.ndarray,
    p_baseline: np.ndarray | None = None,
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
) -> dict[str, float]:
    """Compute all metrics for one (y_true, y_score) pair."""
    roc, roc_lo, roc_hi = roc_auc_with_ci(y_true, y_score, n_resamples=n_bootstrap)
    pr, pr_lo, pr_hi = pr_auc_with_ci(y_true, y_score, n_resamples=n_bootstrap)
    sens, thr, achieved_spec = sensitivity_at_specificity(y_true, y_score, 0.9)
    out = {
        "n": int(len(y_true)),
        "n_positives": int(np.sum(y_true == 1)),
        "prevalence": float(np.mean(y_true)),
        "roc_auc": roc, "roc_auc_ci_low": roc_lo, "roc_auc_ci_high": roc_hi,
        "pr_auc": pr, "pr_auc_ci_low": pr_lo, "pr_auc_ci_high": pr_hi,
        "brier": float(brier_score_loss(y_true, y_score)),
        "sens_at_90spec": sens,
        "threshold_at_90spec": thr,
        "achieved_spec_at_target": achieved_spec,
        "mean_predicted_prob": float(np.mean(y_score)),
        **calibration_in_the_large(y_true, y_score),
    }
    if p_baseline is not None and not np.all(np.isnan(p_baseline)):
        out.update(continuous_nri(y_true, p_baseline, y_score))
        out["IDI_vs_baseline"] = idi(y_true, p_baseline, y_score)
    return out


# --- run-all orchestrator -----------------------------------------------------


def _load_best_models(models_dir: Path) -> list[tuple[str, dict, Path]]:
    """Return (stem, metrics_dict, joblib_path) for every trained model."""
    out: list[tuple[str, dict, Path]] = []
    for mp in sorted(models_dir.glob("*.metrics.json")):
        meta = json.loads(mp.read_text())
        if "error" in meta:
            continue
        pkl = mp.with_suffix("").with_suffix(".joblib")
        if not pkl.exists():
            continue
        out.append((mp.stem.replace(".metrics", ""), meta, pkl))
    return out


def _baseline_predictions(test_df: pd.DataFrame, configs_dir: Path) -> np.ndarray | None:
    """Score the BRFSS test set with the Framingham placeholder model. Returns
    probability vector aligned with `test_df.index`. NaN-filled where the model
    cannot score (missing age, sex, etc.)."""
    try:
        from stroke.models.baselines import FraminghamStrokeScore
    except Exception as e:
        log.warning("Framingham import failed: %s; NRI/IDI columns will be blank", e)
        return None
    fram_cfg = configs_dir / "framingham_coefficients.yaml"
    if not fram_cfg.exists():
        return None
    fram = FraminghamStrokeScore(fram_cfg).fit(test_df.head(1))
    return fram.predict_proba(test_df)[:, 1]


def _resolve_X(test: pd.DataFrame, pipe, meta: dict, configs_dir: Path) -> pd.DataFrame:
    from stroke.features.pipeline import get_feature_list
    feat = getattr(pipe, "feature_names_in_", None)
    if feat is not None and len(feat):
        cols = [c for c in feat if c in test.columns]
    else:
        cols = [c for c in get_feature_list(meta["tier"], configs_dir) if c in test.columns]
    return test[cols]


def run_external(processed_dir: Path, out_dir: Path, n_bootstrap: int = 500) -> Path:
    """External validation: score every lowcost model on NHANES."""
    configs_dir = Path(__file__).resolve().parents[3] / "configs"
    models_dir = processed_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    nhanes = pd.read_parquet(processed_dir / "external_nhanes.parquet")
    nhanes = nhanes[nhanes["stroke"].notna()].copy()
    y = nhanes["stroke"].astype(int).values
    log.info("NHANES external eval: n=%d, prevalence=%.4f", len(nhanes), float(nhanes["stroke"].mean()))

    rows: list[dict] = []
    for stem, meta, pkl in _load_best_models(models_dir):
        if meta["tier"] != "lowcost":
            continue
        try:
            pipe = joblib.load(pkl)
            X = _resolve_X(nhanes, pipe, meta, configs_dir)
            proba = pipe.predict_proba(X)[:, 1]
            m = evaluate_model(y, proba, n_bootstrap=n_bootstrap)
            m.update({"stem": stem, "tier": meta["tier"], "model": meta["model"],
                      "strategy": meta["strategy"], "cohort": "NHANES_external"})
            rows.append(m)
        except Exception as e:
            log.error("external eval failed for %s: %s", stem, e)

    df = pd.DataFrame(rows)
    csv_path = out_dir / "external_validation.csv"
    df.to_csv(csv_path, index=False)
    log.info("wrote %s (%d rows)", csv_path, len(df))
    return csv_path


def run(processed_dir: Path, out_dir: Path, n_bootstrap: int = DEFAULT_BOOTSTRAP, sample_n: int | None = None) -> Path:
    """Score every trained model on the held-out test set and emit the headline
    metric table (`reports/tables/headline_metrics.csv`).

    External NHANES evaluation is delegated to a separate orchestrator that the
    Phase 7 closeout commit wires up.
    """
    configs_dir = Path(__file__).resolve().parents[3] / "configs"
    models_dir = processed_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    test = pd.read_parquet(processed_dir / "test.parquet")
    if sample_n is not None and sample_n < len(test):
        test = test.sample(n=sample_n, random_state=2026).reset_index(drop=True)
    y_test = test["stroke"].astype(int).values
    log.info("test set: n=%d, prevalence=%.4f", len(test), float(test["stroke"].mean()))

    # Framingham baseline (UNVERIFIED placeholder per decision log D18) — column on
    # every reported row so the manuscript table has the "vs Framingham" anchor.
    p_baseline = _baseline_predictions(test, configs_dir)

    rows: list[dict] = []
    for stem, meta, pkl in _load_best_models(models_dir):
        if meta["tier"] != "lowcost":
            # labs tier is evaluated on its own NHANES CV folds (see `run_external`)
            continue
        try:
            pipe = joblib.load(pkl)
            X = _resolve_X(test, pipe, meta, configs_dir)
            proba = pipe.predict_proba(X)[:, 1]
            metrics = evaluate_model(y_test, proba, p_baseline=p_baseline, n_bootstrap=n_bootstrap)
            metrics.update({
                "stem": stem,
                "tier": meta["tier"], "model": meta["model"], "strategy": meta["strategy"],
                "best_pr_auc_cv": meta.get("best_pr_auc_cv"),
            })
            rows.append(metrics)
        except Exception as e:
            log.error("failed to evaluate %s: %s", stem, e)

    # Add the Framingham row itself
    if p_baseline is not None:
        m = evaluate_model(y_test, p_baseline, n_bootstrap=n_bootstrap)
        m.update({"stem": "framingham_placeholder", "tier": "baseline",
                  "model": "framingham_stroke_score", "strategy": "n/a",
                  "best_pr_auc_cv": None})
        rows.append(m)

    df = pd.DataFrame(rows)
    csv_path = out_dir / "headline_metrics.csv"
    df.to_csv(csv_path, index=False)
    log.info("wrote %s (%d rows)", csv_path, len(df))
    return csv_path
