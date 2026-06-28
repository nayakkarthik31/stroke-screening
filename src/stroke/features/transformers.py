"""Custom sklearn-compatible transformers.

Most preprocessing is handled by stock sklearn (`SimpleImputer`, `StandardScaler`,
`OneHotEncoder`) wired up in `pipeline.py`. This module hosts the small handful
of project-specific helpers that don't have a clean sklearn equivalent.

`MissingCodeToNaN` and `AgeBandMidpoint` were folded into `data/harmonize.py` at
Phase 2 (the canonical schema applies them before parquet emission), so they no
longer need to run inside the model pipeline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DropAllNaNRows(BaseEstimator, TransformerMixin):
    """Drop rows whose entire row is NaN. Defensive; rarely needed downstream of
    harmonize.py but useful when chaining pipelines in unit tests on tiny samples."""

    def fit(self, X, y=None):  # noqa: D401
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.dropna(how="all").copy()
        return X[~np.isnan(X).all(axis=1)]
