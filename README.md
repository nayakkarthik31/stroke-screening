# Stroke Screening

Low-cost screening models for early identification of stroke risk using public
health datasets (BRFSS, NHANES). Cross-sectional, pre-registered, TRIPOD+AI
2024 compliant.

> **Research code. Not a clinical decision-support tool.** The model targets
> *prevalent* stroke screening — it does not predict stroke incidence or
> detect acute events. See `reports/manuscript/manuscript.pdf` § Scope of
> inference.

## At a glance

- **Data sources.** BRFSS 2021–2023 combined (development, n = 1,177,855
  adults after exclusions) and NHANES cycle L (external validation, n = 7,191).
- **Outcome.** Self-reported lifetime history of stroke (`CVDSTRK3` /
  `MCQ160F`).
- **Pre-registration.** `reports/pre_analysis_plan.md` v1.0, frozen
  2026-06-18.
- **Reporting standard.** TRIPOD+AI 2024 (Collins et al.) checklist at
  `reports/tripod_ai_checklist.md`.

---

## Quick reproduction guide

There are three reproduction paths depending on how much you want to redo.

| Path | What you do | What you need | Time |
|---|---|---|---|
| **A. Verify only** | Clone repo, download cleaned parquets, run tests | Cleaned bundle from shared drive (~152 MB) | 5 min |
| **B. Rerun the pipeline from raw CDC files** | Clone, download raw bundle, run `make ingest && make cohort` | Raw bundle from shared drive (~290 MB) | 15 min |
| **C. From scratch** | Clone, redownload raw files from CDC, run full pipeline | Internet connection | 30 min |

### Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/stroke-screening.git
cd stroke-screening
```

### Step 2 — Install Python and dependencies

This project requires **Python 3.11 or later**.

```bash
# Create a virtualenv inside the project
python3.11 -m venv .venv
source .venv/bin/activate

# Install the package and its dev dependencies
pip install -e ".[dev]"

# macOS only: XGBoost requires libomp
brew install libomp
```

### Step 3 — Download the data

The raw CDC files and the cleaned parquets are hosted on a shared drive
because they are too large to commit to git. Three bundles are available:

| Bundle | Size | Contents | When to download |
|---|---:|---|---|
| `stroke-screening-raw.zip` | ~290 MB | Original BRFSS zips and NHANES `.XPT` files + `MANIFEST.json` | Paths B and C |
| `stroke-screening-cleaned.zip` | ~152 MB | `data/interim/*.parquet` and `data/processed/*.parquet` | Path A |
| `stroke-screening-everything.zip` | ~450 MB | All of the above | Convenience |

**Shared drive link.** Replace this placeholder with the actual URL once the
upload is complete:

```
https://drive.google.com/drive/folders/<FOLDER_ID>
```

Download the bundle you need, unzip it into the repository root, and confirm
the resulting layout matches:

```
data/
├── raw/
│   ├── MANIFEST.json
│   ├── brfss/LLCP2021XPT.zip
│   ├── brfss/LLCP2022XPT.zip
│   ├── brfss/LLCP2023XPT.zip
│   └── nhanes/*.XPT
├── interim/
│   ├── brfss.parquet
│   └── nhanes.parquet
└── processed/
    ├── train.parquet
    ├── test.parquet
    ├── external_nhanes.parquet
    ├── splits.json
    └── previews/*.csv
```

If you prefer the command line, [`gdown`](https://github.com/wkentaro/gdown)
can fetch from Google Drive:

```bash
pip install gdown
gdown --folder https://drive.google.com/drive/folders/<FOLDER_ID> -O data/
```

### Step 4 — Run and verify

**Path A (verify only).** With the cleaned bundle in place:

```bash
make test
```

All ~25 cleaning-pipeline tests (`test_download`, `test_configs`,
`test_cohort`, `test_leakage`) should pass. To regenerate the human-readable
CSV previews:

```bash
python notebooks/06_share_previews.py
```

**Path B (rerun the pipeline from raw files).** With the raw bundle in place:

```bash
make ingest    # data/raw/*.XPT -> data/interim/*.parquet
make cohort    # data/interim/*.parquet -> data/processed/*.parquet
make test
```

The pipeline is deterministic — your `data/processed/splits.json` should
contain the same per-split hashes recorded in the repository commit you
checked out.

**Path C (from scratch).** No data bundle needed:

```bash
make download  # ~290 MB pulled from CDC, sha256-checked into MANIFEST.json
make ingest
make cohort
make test
```

`make download` is idempotent. Files already present and matching their
manifest hash are skipped on rerun.

---

## What's in this repository

```
configs/             study parameters (variable mappings, cohort rules, model search spaces)
src/stroke/
  data/              download, ingest_brfss, ingest_nhanes, harmonize, cohort
  features/          transformers, pipeline factory
  models/            baselines (Framingham), trees, training loop
  evaluation/        metrics, subgroup analysis, plots
  interpret/         SHAP, simplified score
  cli.py             stroke <command> entry point
data/                raw/, interim/, processed/ — all gitignored, fetched from shared drive
reports/             pre_analysis_plan, decision_log, manuscript, supervisor review pack
tests/               pytest suite (~77 tests)
notebooks/           EDA, XPT-to-CSV converter, preview generator
```

### Edit configs, not code

All study parameters live in `configs/`:

- `variables.yaml` — canonical variable names mapped to BRFSS + NHANES columns
- `cohort.yaml` — inclusion / exclusion rules and split settings
- `features_lowcost.yaml` — variables in the low-cost tier
- `features_labs.yaml` — variables in the lab-augmented tier
- `models.yaml` — estimator search spaces and CV settings

---

## CLI reference

```bash
stroke download                # idempotent CDC download
stroke download --years 2023 --skip-nhanes
stroke download --skip-brfss --nhanes-cycles L

stroke ingest                  # XPT -> harmonised parquet
stroke cohort                  # eligibility filters + deterministic split

stroke train --tier lowcost --model logistic_regression --strategy class_weight_balanced
stroke train --sweep           # 24-run grid (hours at default n-iter=50)

stroke evaluate                # metrics, calibration, subgroup, external validation
stroke report                  # SHAP + simplified score
```

Equivalent `make` targets: `make download | ingest | cohort | train | train-sweep | train-smoke | evaluate | report | test | lint | format`.

---

## Browsing the raw data without SAS

`.XPT` files are not human-readable. After downloading, you can convert
every raw XPT into a sibling CSV with:

```bash
python notebooks/05_xpt_to_csv.py
```

The script writes one CSV per XPT, skips files whose CSV already exists, and
streams in chunks. BRFSS CSVs are large (~1–1.5 GB each, ~440k rows × ~300
columns); NHANES CSVs are small (< 10 MB).

---

## Development

```bash
make test       # pytest
make lint       # ruff + black --check
make format     # ruff --fix + black
pre-commit install
```

---

## Reproducibility guarantees

- Random seeds pinned in `configs/cohort.yaml` and `configs/models.yaml`.
- Every pipeline stage is idempotent — rerunning a stage with unchanged
  inputs produces byte-identical outputs.
- Cross-machine determinism for the train/test split is verified by the
  per-split hashes recorded in `data/processed/splits.json`.
- All downloads are sha256-checked into `data/raw/MANIFEST.json`; server
  ETags are also captured for change detection.

---

## License

This code is released under the MIT License. See `LICENSE` for the full text.

## Citation

If you use this work, please cite the manuscript and the dataset
deposit. Both will be assigned DOIs on publication:

- Manuscript: medRxiv DOI `<TBD>`
- Pre-registration (OSF): DOI `<TBD>`
- Cleaned dataset (OSF or shared drive): DOI / URL `<TBD>`

A `CITATION.cff` file is provided so GitHub renders a "Cite this repository"
button.

## Acknowledgments

Supervised by `<supervisor name>`, `<institution>`. Data acquired from the
U.S. Centers for Disease Control and Prevention (BRFSS, NHANES) — both
publicly available, de-identified.

## Disclaimer

This software and its outputs are for research and educational use only.
They are not validated for clinical decision-making and must not be used as
a stand-alone diagnostic tool.
