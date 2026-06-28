"""Estimator + search-space factory driven by ``configs/models.yaml``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from scipy.stats import loguniform, randint, uniform

from stroke.config import load_yaml


def _resolve_class(class_path: str):
    """Resolve a dotted class path (e.g. ``sklearn.linear_model.LogisticRegression``)."""
    module_name, class_name = class_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


def get_estimator(
    model_name: str,
    config_path: Path,
    prevalence: float | None = None,
    seed: int = 2026,
):
    """Instantiate an estimator with the fixed params from ``configs/models.yaml``.

    For XGBoost, ``scale_pos_weight`` is auto-set from the observed prevalence so
    the imbalance correction matches our pre-registered convention.
    """
    cfg = load_yaml(config_path)
    if model_name not in cfg["models"]:
        raise KeyError(f"unknown model: {model_name!r}; known: {sorted(cfg['models'])}")
    m = cfg["models"][model_name]
    klass = _resolve_class(m["estimator"])
    params = dict(m.get("fixed_params", {}))
    if "random_state" not in params:
        try:
            klass(random_state=seed)
            params["random_state"] = seed
        except (TypeError, ValueError):
            pass
    if model_name == "xgboost" and prevalence is not None and 0 < prevalence < 1:
        params.setdefault("scale_pos_weight", float((1.0 - prevalence) / prevalence))
    return klass(**params)


def get_search_space(model_name: str, config_path: Path) -> dict[str, Any]:
    """Convert the YAML search space to a RandomizedSearchCV-ready dict.

    Parameter names are prefixed with ``clf__`` to address the classifier inside
    the sklearn/imblearn pipeline assembled in ``features.pipeline``.
    """
    cfg = load_yaml(config_path)
    raw = cfg["models"][model_name]["search_space"]
    out: dict[str, Any] = {}
    for param, spec in raw.items():
        t = spec["type"]
        if t == "loguniform":
            out[f"clf__{param}"] = loguniform(float(spec["low"]), float(spec["high"]))
        elif t == "uniform":
            lo, hi = float(spec["low"]), float(spec["high"])
            out[f"clf__{param}"] = uniform(loc=lo, scale=hi - lo)
        elif t == "int":
            out[f"clf__{param}"] = randint(int(spec["low"]), int(spec["high"]) + 1)
        elif t == "choice":
            out[f"clf__{param}"] = list(spec["values"])
        else:
            raise ValueError(f"unknown distribution type: {t!r}")
    return out


def model_family_for(model_name: str) -> str:
    """Map a model name to the pipeline branch it needs (``linear`` or ``tree``)."""
    return "linear" if model_name == "logistic_regression" else "tree"
