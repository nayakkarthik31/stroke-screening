"""Validate that the YAML config files load and have the expected schema."""

from __future__ import annotations

from pathlib import Path

import pytest

from stroke.config import load_yaml


def test_variables_yaml_has_outcome_and_age(config_dir: Path) -> None:
    cfg = load_yaml(config_dir / "variables.yaml")
    assert "stroke" in cfg, "outcome variable 'stroke' must be defined"
    assert cfg["stroke"]["type"] == "binary"
    assert cfg["age"]["type"] == "numeric"


def test_variables_yaml_canonical_to_brfss_mapping(config_dir: Path) -> None:
    cfg = load_yaml(config_dir / "variables.yaml")
    expected = {"stroke", "age", "sex", "bmi", "hypertension", "diabetes", "smoking"}
    missing = expected - cfg.keys()
    assert not missing, f"variables.yaml missing canonical entries: {missing}"


def test_cohort_yaml_has_splits(config_dir: Path) -> None:
    cfg = load_yaml(config_dir / "cohort.yaml")
    assert cfg["splits"]["test_size"] == 0.2
    assert cfg["splits"]["cv_folds"] == 5
    assert isinstance(cfg["splits"]["random_seed"], int)


def test_models_yaml_lists_three_estimators(config_dir: Path) -> None:
    cfg = load_yaml(config_dir / "models.yaml")
    assert set(cfg["models"]) == {"logistic_regression", "random_forest", "xgboost"}
    assert cfg["selection_metric"] == "average_precision"


def test_feature_tier_configs_load(config_dir: Path) -> None:
    lowcost = load_yaml(config_dir / "features_lowcost.yaml")
    labs = load_yaml(config_dir / "features_labs.yaml")
    assert lowcost["name"] == "lowcost"
    assert labs["name"] == "labs"
    assert labs["extends"] == "lowcost"


@pytest.mark.parametrize("fname", ["variables.yaml", "cohort.yaml", "models.yaml"])
def test_config_files_exist(config_dir: Path, fname: str) -> None:
    assert (config_dir / fname).is_file()
