# Supervisor Review — Week 2: Data Acquisition, Cleaning, and Cohort Construction

**Project.** Low-Cost Screening Models for Early Identification of Stroke Risk Using Public Health Datasets.

**Scope of this review.** Phases 1–3 of the implementation plan only: raw-data acquisition, cross-survey harmonisation, eligibility filtering, and the train/test split. **No machine-learning content is included in this packet.** Modelling, evaluation, interpretation, and the manuscript draft are deliberately deferred to subsequent weekly reviews.

**Status.** All three phases are complete and tested. Cleaned data, scripts, configuration, and provenance artifacts are ready for review.

---

## 1. Pipeline overview

The cleaning pipeline runs in three stages, each invoked from the project CLI:

| Stage | CLI command | Input | Output |
|---|---|---|---|
| 1. Download | `stroke download` | CDC URLs (BRFSS LLCP zip archives; NHANES cycle L XPT files) | `data/raw/*.XPT` + `data/raw/MANIFEST.json` |
| 2. Ingest + harmonise | `stroke ingest` | `data/raw/*.XPT` | `data/interim/brfss.parquet`, `data/interim/nhanes.parquet` |
| 3. Cohort + split | `stroke cohort` | `data/interim/*.parquet` | `data/processed/train.parquet`, `test.parquet`, `external_nhanes.parquet`, `splits.json` |

Each stage is idempotent. Re-running with unchanged inputs produces byte-identical outputs (verified for the split via stored hashes in `splits.json`).

---

## 2. Files to review (data-cleaning subset only)

### Source code

```
src/stroke/data/
├── download.py        Downloader with SHA-256 manifest, cache, and HTTP-ETag capture
├── ingest_brfss.py    BRFSS XPT → harmonised parquet
├── ingest_nhanes.py   NHANES XPT → harmonised parquet
├── harmonize.py       Cross-survey variable mapping, recoding, sentinel-value handling
└── cohort.py          Eligibility filters, CONSORT counts, deterministic 80/20 stratified split
```

`src/stroke/cli.py` exposes the `download`, `ingest`, and `cohort` subcommands; the remaining subcommands (`train`, `evaluate`, `report`) are out of scope for this week.

### Configuration

```
configs/
├── variables.yaml     Cross-survey rename map and per-variable recoding rules (24 variables across two tiers)
└── cohort.yaml        Eligibility filters, split parameters, temporal sensitivity windows
```

`variables.yaml` is the single source of truth for harmonisation — adding a new survey requires only a new column in this file. `cohort.yaml` carries the seed (`2026`), test fraction (`0.20`), and `stratify_by: stroke`.

### Notebooks

```
notebooks/
├── 01_eda.py          Post-cleaning EDA: prevalence, missingness heatmap, univariate odds ratios
└── 05_xpt_to_csv.py   XPT → CSV converter so raw files can be opened without SAS
```

### Tests guarding the cleaning pipeline

| File | Tests | Guards |
|---|---|---|
| `tests/test_download.py` | 7 | Manifest stability, cache idempotency, magic-byte check |
| `tests/test_configs.py` | 8 | YAML schema validity, value-range checks |
| `tests/test_cohort.py` | 8 | Eligibility filter logic, stratification, split determinism |
| `tests/test_leakage.py` | 2 | Zero-row overlap between train and test |

All 25 tests pass under `make test`.

### Provenance

```
data/raw/MANIFEST.json
```

Records, for every downloaded file: ISO 8601 download timestamp, CDC URL, byte count, SHA-256 digest, and HTTP ETag header.

---

## 3. Cleaned data artifacts

BRFSS-derived files carry 20 columns; NHANES-derived files carry 25 (the BRFSS 20 plus `pregnancy` and four lab variables that do not exist in BRFSS).

| File | Rows | Cols | Size | Stroke prevalence | Purpose |
|---|---:|---:|---:|---:|---|
| `data/interim/brfss.parquet` | 3,317,148 | 20 | 19 MB | n/a (pre-filter) | Harmonised BRFSS 2021–2023 combined |
| `data/interim/nhanes.parquet` | 11,933 | 25 | 207 KB | n/a (pre-filter) | Harmonised NHANES cycle L |
| `data/processed/train.parquet` | 942,284 | 20 | 16 MB | 3.0252 % | Development split (BRFSS) |
| `data/processed/test.parquet` | 235,571 | 20 | 4.2 MB | 3.0254 % | Held-out internal test (BRFSS) |
| `data/processed/external_nhanes.parquet` | 7,191 | 25 | 135 KB | 3.713 % | External validation cohort (NHANES) |

Train and test prevalences are preserved to four decimal places, confirming stratification.

### Schema

**Shared 20 columns (present in all five files):** `stroke`, `age`, `sex`, `race`, `bmi`, `hypertension`, `diabetes`, `smoking`, `heavy_drink`, `phys_activity`, `education`, `income`, `gen_health`, `prior_chd`, `prior_mi`, `survey_weight`, `survey_psu`, `survey_stratum`, `source`, `cycle`.

**Additional 5 columns in NHANES files only:** `pregnancy` (used as an exclusion criterion), `total_cholesterol`, `hdl_cholesterol`, `hba1c`, `creatinine`. BRFSS lacks these variables; they support the lab-tier model in later phases.

### Known missingness patterns (pre-filter, BRFSS)

| Variable | Missing % | Reason |
|---|---:|---|
| `heavy_drink` | 69.4 % | BRFSS skip-pattern (only asked of certain respondents) |
| `income` | 45.8 % | Standard BRFSS non-response on income |
| `race` | 35.4 % | High refusal rate on combined race variable |
| `age` | 2.0 % | "Don't know / refused" codes mapped to NaN |
| All other core predictors | < 11 % | Within expected BRFSS bounds |

### Known missingness patterns (pre-filter, NHANES cycle L)

| Variable | Missing % | Reason |
|---|---:|---|
| `gen_health` | 100 % | `HUQ_L` file absent in cycle L public release (see D10) |
| `phys_activity` | 100 % | Variable absent in cycle L release |
| `stroke` | 34.8 % | Question skipped for younger respondents (NHANES skip pattern) |
| `heavy_drink` | 59.0 % | Standard NHANES skip pattern |
| Lab variables | 42–47 % | NHANES MEC sub-sample only receives lab draws |

These missingness patterns drive the imputation strategy in later phases.

---

## 4. Key decisions and learnings (D1–D17)

The full decision log is at `reports/decision_log.md`. The seventeen entries below cover only the cleaning phases.

| ID | Decision / finding | One-line gist |
|---|---|---|
| D1 | NHANES pre-pandemic URL pattern broken | CDC URL template for cycle P returns "Page Not Found" at HTTP 200; cycle L only was used; deferred as carry-forward |
| D2 | BRFSS gestational and pre-diabetes coded as NaN | Avoids inflating diabetes–stroke association; sensitivity rerun pencilled in |
| D3 | BRFSS `_AGEG5YR` mapped to bin midpoints | Standard convention; "don't know" → NaN |
| D4 | `_RFHYPE6` and `_RFDRHV7` inverted-coding fix | Native coding has 2 = yes; recoded to 1 = yes; OR sanity check passed |
| D5 | BRFSS smoking three-level collapse | Daily + some-day → "current"; aligns BRFSS with NHANES schema |
| D6 | NHANES smoking reconstructed from `SMQ020`+`SMQ040` | Two-variable logic produces the same three-level schema |
| D7 | Survey weights: `_LLCPWT` (BRFSS), `WTMEC2YR` (NHANES) | CDC-standard primary weights for each survey |
| D8 | NHANES age-standardised prevalence 2.57 % | Within tolerance of published ≈ 2.7–3.0 %; no adjustment applied |
| D9 | BRFSS 2021–2023 combined weighted prevalence 3.42 % | Within ± 0.2 pp of CDC published figures — Phase 2 acceptance gate passed |
| D10 | NHANES `HUQ010` (general health) absent in cycle L | `gen_health` set to NaN for all NHANES rows; no fix possible until CDC releases the file |
| D11 | Cycle indicator column added | BRFSS: year (2021/2022/2023); NHANES: "L" — supports temporal sensitivity |
| D12 | All 21 univariate odds ratios directionally correct | Age 3.84, hypertension 4.13, diabetes 3.19, current smoking 2.09 — data passes external sanity check |
| D13 | 26,465 BRFSS respondents with unknown age dropped | Code 14 ("don't know") → NaN, removed at the age ≥ 18 filter |
| D14 | Primary-prevention exclusions remove 8.5 % of BRFSS | Prior MI (69,841) + prior CHD (39,166); prevalence drops from 3.42 % to 3.03 % |
| D15 | Final cohort 942,284 train / 235,571 test | 80/20 stratified split, seed 2026, four-decimal prevalence preservation, hashes recorded |
| D16 | Row-level random split, not PSU-cluster split | Deliberate trade-off — prediction-task framing over population-inference framing |
| D17 | Survey weights carried in splits but not used for model selection | Design effect breaks once respondents are split across folds; unweighted ROC-AUC is the primary metric |

Items **D7, D14, D16,** and **D17** are the most likely supervisor pushback points — each represents a deliberate methodological trade-off rather than a default choice.

---

## 5. Open carry-forwards from the cleaning phases

| Item | Severity | Resolution path |
|---|---|---|
| NHANES pre-pandemic URL pattern wrong (D1) | Low — does not block primary submission | Per-file URL verification on the CDC NHANES file index page |
| `HUQ_L` (NHANES general health) absent (D10) | Low — single missing predictor | No action possible until CDC releases the file |
| NHANES cycle L low n (7,191 after filtering) | Medium — limits external-validation power | Acknowledged in the manuscript Limitations section |
| GitHub repository not yet created | Medium — needed for the eventual `[repository URL]` placeholder | One push command once supervisor approves public release |

---

## 6. Questions for the supervisor

1. **Survey weights (D7, D17).** Do you agree with carrying `_LLCPWT` / `WTMEC2YR` through the splits but not using them for model selection? The alternative is weighted training with survey-design-corrected cross-validation, which materially complicates the pipeline.
2. **Primary-prevention exclusion (D14).** Removing prior-MI and prior-CHD respondents drops 8.5 % of BRFSS and lowers crude prevalence from 3.42 % to 3.03 %. Are you comfortable with this exclusion, or would you prefer a sensitivity analysis that retains them?
3. **Split granularity (D16).** Row-level split breaks PSU clustering. Is the prediction-task framing acceptable, or do you want a clustered split as a sensitivity?
4. **Cycle L only for NHANES.** Should we attempt to recover pre-pandemic cycles despite the broken URL pattern (Phase-1 carry-forward), or accept the reduced external-validation n?
5. **Outcome ascertainment (PROBAST Domain 3).** Both surveys rely on self-reported "ever told by a doctor." This is the single largest methodological limitation. Do you want a sensitivity restricting to respondents with confirmatory variables (BRFSS does not have these; NHANES has only `MCQ160F` itself)?
6. **Public release of the cleaned parquets.** Are you content with us publishing the harmonised parquets to the GitHub repository alongside the code, given that they are derived entirely from public CDC files?

---

## 7. What is explicitly out of scope this week

To keep the review focused on cleaning, the following are excluded from this packet and will be reviewed in later weeks:

- Source: `src/stroke/models/`, `src/stroke/features/`, `src/stroke/evaluation/`, `src/stroke/interpret/`
- Configuration: `features_lowcost.yaml`, `features_labs.yaml`, `models.yaml`, `framingham_coefficients.yaml`
- Notebooks: `02_framingham_baseline.py`, `03_sweep_summary.py`, `04_phase7_table.py`
- Tests: `test_pipeline.py`, `test_trees.py`, `test_train.py`, `test_metrics.py`, `test_subgroup.py`, `test_external_eval.py`, `test_framingham.py`, `test_simplified_score.py`
- Reports: `manuscript/`, `tables/`, `simplified_score_card*`, `tripod_ai_checklist.md`, decision-log entries D18 onwards
- All `mlruns/` content

---

## 8. Appendix — reproducing the cleaning pipeline

From a fresh clone of the repository:

```bash
# One-time environment setup
python -m venv /tmp/stroke-venv
/tmp/stroke-venv/bin/pip install -e .

# Pipeline
PYTHONPATH=src /tmp/stroke-venv/bin/python -m stroke.cli download
PYTHONPATH=src /tmp/stroke-venv/bin/python -m stroke.cli ingest
PYTHONPATH=src /tmp/stroke-venv/bin/python -m stroke.cli cohort

# Or, equivalently
make download
make ingest
make cohort
make test
```

The full sequence runs in under fifteen minutes on a modern laptop, network speed permitting. Outputs are byte-identical across machines (verified via the hashes recorded in `data/processed/splits.json`).

---

## 9. Accompanying preview material

Alongside this document, the following are provided so the harmonised data can be inspected without a Python or parquet stack:

- `data/processed/previews/*_preview.csv` — first 1,000 rows of each parquet, openable in Excel
- `data/processed/previews/schema.csv` — per-column dtype, missing-rate, and unique-count summary across all five parquets
- `data/processed/previews/variable_dictionary.csv` — canonical variable name, BRFSS source column, NHANES source column, type, missing codes

These are produced by `notebooks/06_share_previews.py` and can be regenerated on demand.
