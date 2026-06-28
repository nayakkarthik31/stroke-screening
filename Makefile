PYTHON ?= python
PIP ?= pip

.PHONY: help install download ingest cohort train evaluate report all test lint format clean

help:
	@echo "Targets:"
	@echo "  install   - install package + dev deps + pre-commit hooks"
	@echo "  download  - fetch BRFSS and NHANES raw files"
	@echo "  ingest    - parse XPT files into harmonized parquet"
	@echo "  cohort    - apply inclusion/exclusion, build splits"
	@echo "  train     - train one model (use --tier/--model/--strategy via stroke CLI directly)"
	@echo "  train-sweep - full 24-run grid at default n-iter (hours)"
	@echo "  train-smoke - fast smoke sweep (12 configs, n_iter=3, n=50k, ~10 min)"
	@echo "  evaluate  - compute metrics on the held-out test set"
	@echo "  report    - SHAP, simplified score, figures"
	@echo "  all       - download -> ingest -> cohort -> train -> evaluate -> report"
	@echo "  test      - pytest"
	@echo "  lint      - ruff + black --check"
	@echo "  format    - ruff --fix + black"
	@echo "  clean     - remove interim/processed/report artifacts"

install:
	$(PIP) install -e ".[dev]"
	pre-commit install

download:
	$(PYTHON) -m stroke.cli download

ingest:
	$(PYTHON) -m stroke.cli ingest

cohort:
	$(PYTHON) -m stroke.cli cohort

train:
	$(PYTHON) -m stroke.cli train

train-sweep:
	$(PYTHON) -m stroke.cli train --sweep

train-smoke:
	$(PYTHON) -m stroke.cli train --sweep --tiers lowcost \
		--strategies none class_weight_balanced smote_nc threshold_tune \
		--models logistic_regression random_forest xgboost \
		--n-iter 3 --sample-n 50000

evaluate:
	$(PYTHON) -m stroke.cli evaluate

report:
	$(PYTHON) -m stroke.cli report

all: download ingest cohort train evaluate report

test:
	pytest -v

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

clean:
	rm -rf data/interim/* data/processed/*
	rm -rf reports/figures/* reports/tables/*
	find . -type d -name __pycache__ -exec rm -rf {} +
