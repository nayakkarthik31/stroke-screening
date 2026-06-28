"""Clinical baseline scores.

`FraminghamStrokeScore` is a sex-specific Cox proportional-hazards reimplementation
of the Framingham Stroke Risk Profile. **The coefficients are loaded from
`configs/framingham_coefficients.yaml`, which currently ships UNVERIFIED placeholder
values.** See that file's header and `reports/decision_log.md` D18 for the
verification carry-forward.

The model's algorithmic structure is correct and tested for monotonicity. Replace
the placeholder coefficient values with the verified Wolf 1991 / Dufouil 2017
values before claiming Phase 4 done.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from stroke.config import load_yaml

log = logging.getLogger(__name__)


# Map canonical predictors to the slots the FSRP needs. Several FSRP inputs are
# not available in BRFSS at all; these default to ``0`` (i.e., assume absent),
# which is conservative and consistent with primary-prevention screening use.
def _to_fsrp_features(row: pd.Series) -> dict[str, float]:
    age = float(row.get("age", np.nan))
    # Self-reported hypertension in BRFSS does not give SBP; use the population
    # mean SBP (≈ 130 mmHg) as a proxy centred at 120.
    sbp_proxy = 130.0 if float(row.get("hypertension", 0) or 0) == 1.0 else 120.0
    antihypertensive = 1.0 if float(row.get("hypertension", 0) or 0) == 1.0 else 0.0
    smoking_current = 1.0 if str(row.get("smoking", "")) == "current" else 0.0
    diabetes = 1.0 if float(row.get("diabetes", 0) or 0) == 1.0 else 0.0
    prior_cvd = 1.0 if (float(row.get("prior_chd", 0) or 0) == 1.0
                        or float(row.get("prior_mi", 0) or 0) == 1.0) else 0.0
    # AF and LVH-ECG are not in BRFSS — assume absent.
    atrial_fibrillation = 0.0
    lvh_ecg = 0.0
    return {
        "age_years": age,
        "sbp_per_10mmhg": (sbp_proxy - 120.0) / 10.0,
        "antihypertensive": antihypertensive,
        "smoking_current": smoking_current,
        "diabetes": diabetes,
        "prior_cvd": prior_cvd,
        "atrial_fibrillation": atrial_fibrillation,
        "lvh_ecg": lvh_ecg,
    }


class FraminghamStrokeScore(BaseEstimator, ClassifierMixin):
    """Sex-specific Cox PH stroke risk score.

    Parameters
    ----------
    coefficients_path : Path
        YAML file structured per ``configs/framingham_coefficients.yaml``.
    version : str
        Which coefficient block to use (``"wolf_1991"`` or ``"dufouil_2017"``).
    """

    def __init__(self, coefficients_path: Path | str, version: str = "wolf_1991") -> None:
        self.coefficients_path = Path(coefficients_path)
        self.version = version

    def fit(self, X: pd.DataFrame, y=None) -> "FraminghamStrokeScore":
        cfg = load_yaml(self.coefficients_path)
        self.cfg_ = cfg
        self._verified = cfg["versions"][self.version].get("verified", False)
        self.male_ = cfg["male"]
        self.female_ = cfg["female"]
        self.classes_ = np.array([0, 1])
        if not self._verified:
            log.warning(
                "Framingham coefficients are UNVERIFIED placeholders (version=%s). "
                "Baseline metrics produced are illustrative only. See "
                "configs/framingham_coefficients.yaml for verification instructions.",
                self.version,
            )
        return self

    def _linear_predictor(self, features: dict[str, float], sex: str) -> float:
        params = self.male_ if sex == "male" else self.female_
        coefs = params["coefficients"]
        if pd.isna(features["age_years"]):
            return float("nan")
        lp = params.get("intercept_shift", 0.0)
        for key, beta in coefs.items():
            x = features[key]
            if pd.isna(x):
                x = 0.0
            lp += beta * x
        return float(lp)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "cfg_"):
            self.fit(X)
        probs = np.zeros((len(X), 2))
        for i, (_, row) in enumerate(X.iterrows()):
            sex = str(row.get("sex", "")).lower()
            sex_block = "male" if sex == "male" else "female"
            S0 = float((self.male_ if sex_block == "male" else self.female_)["baseline_survival_10y"])
            features = _to_fsrp_features(row)
            lp = self._linear_predictor(features, sex_block)
            if np.isnan(lp):
                p = np.nan
            else:
                # Cox PH 10-year stroke probability
                survival = max(min(S0 ** np.exp(lp), 1.0), 0.0)
                p = 1.0 - survival
            probs[i, 1] = p
            probs[i, 0] = 1.0 - p
        return probs

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def is_verified(self) -> bool:
        return bool(getattr(self, "_verified", False))
