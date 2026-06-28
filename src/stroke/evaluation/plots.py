"""ROC, PR, and calibration plots for the Phase 7 figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve


def plot_roc_overlay(
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "ROC curves",
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, y_true, y_score in pairs:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        ax.plot(fpr, tpr, label=f"{label} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def plot_pr_overlay(
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "Precision-Recall curves",
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, y_true, y_score in pairs:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        ap = average_precision_score(y_true, y_score)
        ax.plot(recall, precision, label=f"{label} (AP={ap:.3f})")
    # Prevalence reference line
    prevs = [float(np.mean(y_true)) for _, y_true, _ in pairs]
    if prevs:
        ax.axhline(y=np.mean(prevs), color="grey", linestyle="--", alpha=0.4,
                   label=f"prevalence = {np.mean(prevs):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def emit_phase7_figures(processed_dir: Path, out_dir: Path) -> list[Path]:
    """Top-5 lowcost models + Framingham baseline: overlaid ROC / PR / calibration."""
    import json
    import joblib
    import pandas as pd
    from stroke.features.pipeline import get_feature_list

    configs_dir = Path(__file__).resolve().parents[3] / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(processed_dir / "test.parquet")
    y = test["stroke"].astype(int).values

    models_dir = processed_dir / "models"
    entries: list[tuple[float, str, np.ndarray, np.ndarray]] = []
    for mp in sorted(models_dir.glob("lowcost__*.metrics.json")):
        meta = json.loads(mp.read_text())
        if "error" in meta:
            continue
        pkl = mp.with_suffix("").with_suffix(".joblib")
        if not pkl.exists():
            continue
        pipe = joblib.load(pkl)
        feat = getattr(pipe, "feature_names_in_", None)
        cols = list(feat) if feat is not None and len(feat) else \
               [c for c in get_feature_list(meta["tier"], configs_dir) if c in test.columns]
        try:
            score = pipe.predict_proba(test[cols])[:, 1]
        except Exception:
            continue
        label = f"{meta['model']}+{meta['strategy']}"
        entries.append((float(meta.get("best_pr_auc_cv", 0)), label, y, score))
    entries.sort(reverse=True)
    top = [(label, y_t, s) for _, label, y_t, s in entries[:5]]

    # Framingham baseline overlay (UNVERIFIED placeholder)
    try:
        from stroke.models.baselines import FraminghamStrokeScore
        fram_cfg = configs_dir / "framingham_coefficients.yaml"
        fram = FraminghamStrokeScore(fram_cfg).fit(test.head(1))
        fram_score = fram.predict_proba(test)[:, 1]
        if not np.all(np.isnan(fram_score)):
            top.append(("Framingham (UNVERIFIED)", y, fram_score))
    except Exception:
        pass

    emitted: list[Path] = []
    if top:
        emitted.append(plot_roc_overlay(top, out_dir / "phase7_roc_overlay.png",
                                         "BRFSS test set — ROC (top 5 lowcost + Framingham)"))
        emitted.append(plot_pr_overlay(top, out_dir / "phase7_pr_overlay.png",
                                        "BRFSS test set — Precision-Recall"))
        emitted.append(plot_calibration_overlay(top, out_dir / "phase7_calibration.png",
                                                  title="BRFSS test set — Calibration"))
    return emitted


def plot_calibration_overlay(
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    out_path: Path,
    n_bins: int = 10,
    title: str = "Calibration (reliability) plots",
) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, y_true, y_score in pairs:
        prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=n_bins, strategy="quantile")
        ax.plot(prob_pred, prob_true, marker="o", label=label)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed event rate")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path
