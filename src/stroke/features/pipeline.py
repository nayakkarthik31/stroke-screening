"""Build the sklearn / imblearn pipeline for a given (tier × model_family × strategy).

The pipeline factory is the single seam between data harmonization and model fitting.
Callers in `models/train.py` build a pipeline once per (tier, model_family, strategy)
combination and hand it to RandomizedSearchCV.

Contract on input shape:
    The caller passes X as a pandas DataFrame whose columns are the feature list
    returned by `get_feature_list(tier, config_dir)`, in that order. This contract
    matters specifically for SMOTE-NC, which uses positional indices for the
    categorical-feature flag.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from stroke.config import load_yaml

Tier = Literal["lowcost", "labs"]
ModelFamily = Literal["linear", "tree"]
Strategy = Literal["none", "class_weight_balanced", "smote_nc", "threshold_tune"]

_TYPE_NUMERIC = "numeric"
_TYPE_BINARY = "binary"
_TYPE_CATEGORICAL = "categorical"
_TYPE_ORDINAL = "ordinal"


# --- feature resolution -------------------------------------------------------


def get_feature_list(tier: str, config_dir: Path) -> list[str]:
    """Resolve the canonical feature list for ``tier``, following any ``extends``."""
    cfg = load_yaml(config_dir / f"features_{tier}.yaml")
    features = list(cfg.get("features") or [])
    if cfg.get("extends"):
        base = load_yaml(config_dir / f"features_{cfg['extends']}.yaml")
        features = list(base["features"]) + list(cfg.get("additional_features", []))
    return features


def categorize_features(features: list[str], config_dir: Path) -> dict[str, list[str]]:
    """Split ``features`` by the type recorded in ``configs/variables.yaml``."""
    var = load_yaml(config_dir / "variables.yaml")
    buckets: dict[str, list[str]] = {
        _TYPE_NUMERIC: [], _TYPE_BINARY: [],
        _TYPE_CATEGORICAL: [], _TYPE_ORDINAL: [],
    }
    for f in features:
        entry = var.get(f)
        if not entry:
            continue
        t = entry.get("type")
        if t in buckets:
            buckets[t].append(f)
    return buckets


# --- preprocessing ColumnTransformer ------------------------------------------


def _make_impute_only(by_type: dict[str, list[str]]) -> ColumnTransformer:
    """Type-aware imputation only. Used as the first stage when SMOTE-NC follows,
    because SMOTE-NC requires NaN-free inputs and needs to see the raw (binary/cat)
    values to do its nominal interpolation correctly."""
    transformers = []
    if by_type[_TYPE_NUMERIC]:
        transformers.append(("num", SimpleImputer(strategy="median"), by_type[_TYPE_NUMERIC]))
    if by_type[_TYPE_BINARY]:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), by_type[_TYPE_BINARY]))
    if by_type[_TYPE_CATEGORICAL]:
        transformers.append(("cat", SimpleImputer(strategy="most_frequent"), by_type[_TYPE_CATEGORICAL]))
    if by_type[_TYPE_ORDINAL]:
        transformers.append(("ord", SimpleImputer(strategy="median"), by_type[_TYPE_ORDINAL]))
    ct = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")


def _make_encode_only(by_type: dict[str, list[str]], model_family: ModelFamily) -> ColumnTransformer:
    """Type-aware scaling + OHE only (no imputation). Used as the post-SMOTE-NC
    stage when the inputs are already imputed by `_make_impute_only`."""
    if model_family == "linear":
        num_pipe = StandardScaler()
        bin_pipe = "passthrough"
        cat_pipe = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
        ord_pipe = StandardScaler()
    elif model_family == "tree":
        num_pipe = "passthrough"
        bin_pipe = "passthrough"
        cat_pipe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        ord_pipe = "passthrough"
    else:
        raise ValueError(f"unknown model_family: {model_family!r}")
    transformers = []
    if by_type[_TYPE_NUMERIC]:
        transformers.append(("num", num_pipe, by_type[_TYPE_NUMERIC]))
    if by_type[_TYPE_BINARY]:
        transformers.append(("bin", bin_pipe, by_type[_TYPE_BINARY]))
    if by_type[_TYPE_CATEGORICAL]:
        transformers.append(("cat", cat_pipe, by_type[_TYPE_CATEGORICAL]))
    if by_type[_TYPE_ORDINAL]:
        transformers.append(("ord", ord_pipe, by_type[_TYPE_ORDINAL]))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def _make_preprocess(by_type: dict[str, list[str]], model_family: ModelFamily) -> ColumnTransformer:
    """Combined impute + scale/OHE in one step. Used for all strategies except SMOTE-NC."""
    if model_family == "linear":
        num_pipe = SkPipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
        bin_pipe = SimpleImputer(strategy="most_frequent")
        cat_pipe = SkPipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
        ])
        ord_pipe = SkPipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ])
    elif model_family == "tree":
        num_pipe = SimpleImputer(strategy="median")
        bin_pipe = SimpleImputer(strategy="most_frequent")
        cat_pipe = SkPipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        ord_pipe = SimpleImputer(strategy="median")
    else:
        raise ValueError(f"unknown model_family: {model_family!r}")

    transformers = []
    if by_type[_TYPE_NUMERIC]:
        transformers.append(("num", num_pipe, by_type[_TYPE_NUMERIC]))
    if by_type[_TYPE_BINARY]:
        transformers.append(("bin", bin_pipe, by_type[_TYPE_BINARY]))
    if by_type[_TYPE_CATEGORICAL]:
        transformers.append(("cat", cat_pipe, by_type[_TYPE_CATEGORICAL]))
    if by_type[_TYPE_ORDINAL]:
        transformers.append(("ord", ord_pipe, by_type[_TYPE_ORDINAL]))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


# --- imbalance strategy + final pipeline assembly -----------------------------


def _apply_class_weight(estimator: BaseEstimator) -> BaseEstimator:
    """Return a clone of ``estimator`` with ``class_weight='balanced'`` set where
    supported. XGBoost uses ``scale_pos_weight`` (set in `models/train.py` from
    observed class counts) and is left untouched here."""
    est = clone(estimator)
    params = est.get_params()
    if "class_weight" in params:
        est.set_params(class_weight="balanced")
    return est


def build_pipeline(
    tier: Tier,
    model_family: ModelFamily,
    strategy: Strategy,
    estimator: BaseEstimator,
    config_dir: Path,
    features_override: list[str] | None = None,
):
    """Assemble the full training pipeline.

    Steps:
        ``smote_nc``    → ``smote`` → ``pre`` → ``clf``  (imblearn Pipeline)
        all others      →            ``pre`` → ``clf``   (sklearn Pipeline)

    For ``threshold_tune`` no resampling or weighting is applied at fit time;
    the decision threshold is selected post-hoc in evaluation.

    ``features_override`` lets the caller pin the exact feature list (e.g., after
    dropping all-NaN columns at training time); when None, the canonical list
    from ``configs/features_<tier>.yaml`` is used.
    """
    features = features_override if features_override is not None \
        else get_feature_list(tier, config_dir)
    by_type = categorize_features(features, config_dir)
    pre = _make_preprocess(by_type, model_family)

    if strategy not in ("none", "class_weight_balanced", "smote_nc", "threshold_tune"):
        raise ValueError(f"unknown strategy: {strategy!r}")

    final_estimator = (
        _apply_class_weight(estimator) if strategy == "class_weight_balanced"
        else clone(estimator)
    )

    if strategy == "smote_nc":
        from imblearn.over_sampling import SMOTE, SMOTENC
        from imblearn.pipeline import Pipeline as ImbPipeline

        # SMOTE-NC requires NaN-free input. Split into impute (stage 1) →
        # SMOTE-NC (stage 2) → encode/scale (stage 3) → classifier (stage 4).
        impute = _make_impute_only(by_type)
        encode = _make_encode_only(by_type, model_family)

        # After impute, ColumnTransformer concatenates columns in transformer
        # order: numeric, binary, categorical, ordinal. SMOTE-NC categorical
        # indices are the binary + categorical block in that concatenated output.
        n_num = len(by_type[_TYPE_NUMERIC])
        n_bin = len(by_type[_TYPE_BINARY])
        n_cat = len(by_type[_TYPE_CATEGORICAL])
        cat_idx = list(range(n_num, n_num + n_bin + n_cat))

        if not cat_idx:
            smote = SMOTE(random_state=2026)
        else:
            smote = SMOTENC(categorical_features=cat_idx, random_state=2026)
        return ImbPipeline([
            ("impute", impute),
            ("smote", smote),
            ("encode", encode),
            ("clf", final_estimator),
        ])

    return SkPipeline([("pre", pre), ("clf", final_estimator)])
