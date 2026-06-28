"""Phase 4 — apply Framingham baseline to BRFSS held-out test set.

NOTE: coefficients in `configs/framingham_coefficients.yaml` are UNVERIFIED placeholders.
The metrics produced below are illustrative only until those coefficients are replaced
with the Wolf 1991 / Dufouil 2017 values. See `reports/decision_log.md` D18.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)

from stroke.models.baselines import FraminghamStrokeScore

REPO_ROOT = Path(__file__).resolve().parents[1]
PROCESSED = REPO_ROOT / "data" / "processed"
TABLES = REPO_ROOT / "reports" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)

CFG = REPO_ROOT / "configs" / "framingham_coefficients.yaml"


def main() -> None:
    test = pd.read_parquet(PROCESSED / "test.parquet")
    print(f"BRFSS test set: {len(test):,} rows")

    model = FraminghamStrokeScore(CFG, version="wolf_1991").fit(test.head(1))
    assert not model.is_verified, "expected unverified placeholder coefficients"

    # Score every row; drop NaN scores (missing age etc.)
    proba = model.predict_proba(test)[:, 1]
    mask = ~np.isnan(proba) & test["stroke"].notna().values
    y = test.loc[mask, "stroke"].astype(int).values
    p = proba[mask]
    n = int(mask.sum())
    prev = float(y.mean())
    print(f"scored: {n:,} rows; observed prevalence {prev*100:.2f}%")

    rows = [
        {"metric": "ROC-AUC", "value": float(roc_auc_score(y, p))},
        {"metric": "PR-AUC (average precision)", "value": float(average_precision_score(y, p))},
        {"metric": "Brier score", "value": float(brier_score_loss(y, p))},
        {"metric": "mean predicted probability", "value": float(np.mean(p))},
        {"metric": "max predicted probability", "value": float(np.max(p))},
        {"metric": "min predicted probability", "value": float(np.min(p))},
        {"metric": "n scored", "value": n},
        {"metric": "n positives", "value": int(y.sum())},
        {"metric": "coefficients_verified", "value": int(model.is_verified)},
    ]
    df = pd.DataFrame(rows)
    out = TABLES / "framingham_baseline_metrics.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {out}")

    # Also write a structured JSON for the metrics manifest
    (TABLES / "framingham_baseline_metrics.json").write_text(json.dumps({
        "model": "FraminghamStrokeScore",
        "version": "wolf_1991",
        "coefficients_verified": False,
        "warning": "UNVERIFIED placeholder coefficients - metrics are illustrative only",
        "metrics": {r["metric"]: r["value"] for r in rows},
    }, indent=2))


if __name__ == "__main__":
    main()
