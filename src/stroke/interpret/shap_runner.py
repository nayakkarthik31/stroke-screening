"""SHAP analysis on the best lowcost XGBoost (or tree) model."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _pick_best_tree(models_dir: Path) -> tuple[Path, dict] | None:
    """Return the tree model (RF or XGBoost) with highest CV PR-AUC, lowcost tier."""
    best: tuple[Path, dict] | None = None
    best_pr = -1.0
    for mp in sorted(models_dir.glob("lowcost__*.metrics.json")):
        meta = json.loads(mp.read_text())
        if "error" in meta or meta.get("model") not in ("xgboost", "random_forest"):
            continue
        pr = float(meta.get("best_pr_auc_cv", -1))
        if pr > best_pr:
            best_pr = pr
            best = (mp.with_suffix("").with_suffix(".joblib"), meta)
    return best


def run(processed_dir: Path, out_dir: Path, sample_n: int = 5000) -> list[Path]:
    """Compute SHAP values on the best tree model and emit summary + bar plots."""
    import shap

    out_dir.mkdir(parents=True, exist_ok=True)
    configs_dir = Path(__file__).resolve().parents[3] / "configs"

    picked = _pick_best_tree(processed_dir / "models")
    if not picked:
        log.warning("no lowcost tree model available; skipping SHAP")
        return []
    pkl, meta = picked
    pipe = joblib.load(pkl)
    log.info("SHAP target: %s (PR-AUC CV %.4f)", pkl.name, meta.get("best_pr_auc_cv", float("nan")))

    test = pd.read_parquet(processed_dir / "test.parquet")
    if sample_n and sample_n < len(test):
        test = test.sample(n=sample_n, random_state=2026).reset_index(drop=True)

    from stroke.features.pipeline import get_feature_list
    feat = getattr(pipe, "feature_names_in_", None)
    cols = list(feat) if feat is not None and len(feat) else \
           [c for c in get_feature_list(meta["tier"], configs_dir) if c in test.columns]
    X_raw = test[cols]

    # Apply the pipeline's preprocessing only (everything except the classifier).
    classifier = pipe.named_steps["clf"]
    pre_steps = [(n, s) for n, s in pipe.steps if n != "clf"]
    from sklearn.pipeline import Pipeline as _SkP
    pre = _SkP(pre_steps) if pre_steps else None
    X_t = pre.transform(X_raw) if pre is not None else X_raw.values

    # TreeExplainer works on RandomForestClassifier and XGBClassifier.
    try:
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_t)
        if isinstance(shap_values, list):  # binary RF returns [class0, class1]
            shap_values = shap_values[1]
    except Exception as e:
        log.error("SHAP failed: %s", e)
        return []

    # Get readable column names after preprocessing.
    try:
        feat_names = pre.get_feature_names_out().tolist()
    except Exception:
        feat_names = [f"feat_{i}" for i in range(X_t.shape[1])]

    emitted: list[Path] = []
    # Summary bar plot
    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, features=X_t, feature_names=feat_names,
                      plot_type="bar", show=False, max_display=15)
    fig.tight_layout()
    bar_path = out_dir / "shap_summary_bar.png"
    fig.savefig(bar_path, dpi=130)
    plt.close(fig)
    emitted.append(bar_path)

    # Beeswarm (global)
    fig = plt.figure(figsize=(8, 6))
    shap.summary_plot(shap_values, features=X_t, feature_names=feat_names,
                      show=False, max_display=15)
    fig.tight_layout()
    bee_path = out_dir / "shap_summary_beeswarm.png"
    fig.savefig(bee_path, dpi=130)
    plt.close(fig)
    emitted.append(bee_path)

    # Stratified beeswarms by sex and by age band (pre-analysis plan §14)
    def _emit_stratified(mask_by_group: dict[str, np.ndarray], stratum: str) -> None:
        for group_label, mask in mask_by_group.items():
            if mask.sum() < 100:
                continue
            fig = plt.figure(figsize=(8, 6))
            shap.summary_plot(shap_values[mask], features=X_t[mask],
                              feature_names=feat_names, show=False, max_display=15)
            ax = plt.gca()
            ax.set_title(f"SHAP beeswarm — {stratum} = {group_label}")
            fig.tight_layout()
            p = out_dir / f"shap_beeswarm_{stratum}_{group_label}.png"
            fig.savefig(p, dpi=130)
            plt.close(fig)
            emitted.append(p)

    sex_masks = {"male": (test["sex"] == "male").values,
                 "female": (test["sex"] == "female").values}
    _emit_stratified(sex_masks, "sex")

    age = test["age"].values
    age_masks = {
        "lt45": age < 45,
        "45_64": (age >= 45) & (age <= 64),
        "ge65": age >= 65,
    }
    _emit_stratified(age_masks, "age")

    return emitted
