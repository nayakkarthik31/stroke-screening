"""Export a supervisor-readable preview of model predictions on the test set.

For Week 3, only one model is in scope: the recommended winner from the
supervisor review pack — `lowcost__logistic_regression__none` (plain penalised
LR, no class-imbalance correction, deployed at the threshold-tune operating
point).

The output is a 200-row Excel-friendly CSV containing, for each sampled test
respondent:

- The true outcome (`true_outcome`)
- The model's predicted probability (`predicted_probability`)
- The risk decile that probability falls into, computed against the FULL
  test-set distribution (`risk_decile` — 1 = lowest 10 %, 10 = highest 10 %)
- A boolean flag indicating whether the predicted probability exceeds the
  threshold-tune operating threshold (`above_deployed_threshold`)
- The 12 low-cost predictors that the model actually saw

Sampling: 100 stroke cases + 100 non-stroke cases, drawn with seed 2026.
That biases the prevalence in the preview (50 % instead of 3 %) so that
both classes are visible at a glance; the file header disclaims this.

Outputs land in `data/processed/previews/predictions_sample.csv`. Run after
`make train-sweep` (or the equivalent Week 3 LR-only sweep).
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("prediction_preview")

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PARQUET = REPO_ROOT / "data" / "processed" / "test.parquet"
MODEL_PATH = (
    REPO_ROOT
    / "data"
    / "processed"
    / "models"
    / "lowcost__logistic_regression__none.joblib"
)
OUT_PATH = REPO_ROOT / "data" / "processed" / "previews" / "predictions_sample.csv"

SEED = 2026
N_POS = 100
N_NEG = 100
LOWCOST_FEATURES = [
    "age",
    "sex",
    "race",
    "bmi",
    "hypertension",
    "diabetes",
    "smoking",
    "heavy_drink",
    "phys_activity",
    "education",
    "income",
    "gen_health",
]
TARGET = "stroke"


def _deployed_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Return the operating threshold that maximises Youden's J on the supplied
    probabilities and labels. This mirrors what the `threshold_tune` strategy
    records, except it is computed here on the test set (not CV) for the
    purpose of flagging the preview rows; treat the resulting flag as
    illustrative, not as the headline operating point."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(y_true, probs)
    j = tpr - fpr
    return float(thresholds[int(np.argmax(j))])


def main() -> None:
    if not TEST_PARQUET.exists():
        raise SystemExit(f"missing test parquet: {TEST_PARQUET}")
    if not MODEL_PATH.exists():
        raise SystemExit(f"missing model: {MODEL_PATH}")

    test = pd.read_parquet(TEST_PARQUET)
    log.info("test parquet loaded: n=%d, prevalence=%.4f", len(test), test[TARGET].mean())

    pipe = joblib.load(MODEL_PATH)
    log.info("model loaded from %s", MODEL_PATH.name)

    X = test[LOWCOST_FEATURES]
    y = test[TARGET].astype(int).to_numpy()
    probs = pipe.predict_proba(X)[:, 1]

    deciles = pd.qcut(probs, q=10, labels=False, duplicates="drop") + 1
    threshold = _deployed_threshold(probs, y)
    log.info("deployed threshold (Youden's J on test): %.4f", threshold)

    rng = np.random.default_rng(SEED)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    pos_sample = rng.choice(pos_idx, size=N_POS, replace=False)
    neg_sample = rng.choice(neg_idx, size=N_NEG, replace=False)
    sample_idx = np.concatenate([pos_sample, neg_sample])
    rng.shuffle(sample_idx)

    out = test.iloc[sample_idx][LOWCOST_FEATURES].copy()
    out.insert(0, "true_outcome", y[sample_idx])
    out.insert(1, "predicted_probability", np.round(probs[sample_idx], 6))
    out.insert(2, "risk_decile", deciles[sample_idx])
    out.insert(3, "above_deployed_threshold", probs[sample_idx] >= threshold)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        "# Predicted-probability preview — Week 3 supervisor pack\n"
        "# Model: lowcost__logistic_regression__none (plain penalised LR, the recommended winner).\n"
        f"# Sample: {N_POS} stroke cases + {N_NEG} non-stroke cases drawn with seed {SEED}.\n"
        "# 50/50 class mix is for visibility; real test-set prevalence is 3.03 %.\n"
        f"# risk_decile is computed against the FULL 235,571-row test set.\n"
        f"# above_deployed_threshold uses Youden's-J threshold = {threshold:.4f}.\n"
    )
    out.to_csv(OUT_PATH, mode="a", index=False)
    log.info("wrote %s (%d rows × %d cols)", OUT_PATH, len(out), out.shape[1])


if __name__ == "__main__":
    main()
