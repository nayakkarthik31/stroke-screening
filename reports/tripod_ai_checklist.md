# TRIPOD+AI 2024 Compliance Map

Reference: Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. doi:10.1136/bmj-2023-078378. Expanded checklist version 7-February-2024.

This document walks every TRIPOD+AI item and records:

- **Applicability.** D = applies to model Development; E = applies to model Evaluation; D;E = both.
- **Status at protocol stage (Phase 0).** ✅ = addressed in this protocol; 🟡 = partly addressed, completion pending; ⬜ = to be completed at the results stage.
- **Where addressed.** Specific file(s) in this repository.
- **Notes.** Anything an external reviewer should know.

The status column is updated as the project progresses. By the end of Phase 9 every item should be ✅.

---

## TITLE

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 1 | Identify as a prediction-model study; state target population and outcome | D;E | ✅ | `medrxiv_protocol.md` (Title); `reports/pre_analysis_plan.md` §1 |

**Notes.** Title explicitly says "Study Protocol" and identifies stroke risk as the outcome and the U.S. adult population as the target.

---

## ABSTRACT

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 2 | Structured abstract following TRIPOD+AI for Abstracts | D;E | ✅ | `medrxiv_protocol.md` (Abstract) |

**Notes.** Abstract is structured (Background / Objectives / Methods / Ethics and dissemination / Registration).

---

## INTRODUCTION

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 3a | Healthcare context, rationale, references to existing models | D;E | ✅ | `medrxiv_protocol.md` (Introduction); `reports/literature.md` |
| 3b | Target population, intended purpose, intended users | D;E | ✅ | `medrxiv_protocol.md` (Introduction); `pre_analysis_plan.md` §1 |
| 3c | Known health inequalities between sociodemographic groups | D;E | ✅ | `reports/literature.md` (U.S. stroke health inequalities); detailed paragraph + citations committed in Phase 9 manuscript |
| 4 | Specify study objectives; development vs. validation vs. both | D;E | ✅ | `pre_analysis_plan.md` §2 |

**Notes for 3c.** Subgroup-performance analysis by age, sex, and race is pre-specified. A more explicit literature paragraph on known U.S. stroke health inequalities will be added to the results-paper Introduction.

---

## METHODS

### Data and participants

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 5a | Data sources for development and evaluation; rationale; representativeness | D;E | ✅ | `medrxiv_protocol.md` (Methods → Data sources); `pre_analysis_plan.md` §4 |
| 5b | Dates of participant data collection | D;E | ✅ | BRFSS 2021–2023; NHANES 2017–March 2020 and 2021–2023 — recorded in protocol Methods |
| 6a | Study setting, number and location of centres | D;E | ✅ | U.S. national surveys, all 50 states (BRFSS) and nationally representative MEC (NHANES) — protocol Methods |
| 6b | Eligibility criteria | D;E | ✅ | `pre_analysis_plan.md` §6; `configs/cohort.yaml` |
| 6c | Treatments received and how handled | D;E | ✅ | Not applicable: cross-sectional self-report; no treatment effects modelled. Stated explicitly. |

### Data preparation, outcome, predictors

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 7 | Pre-processing and quality checks; consistency across sociodemographic groups | D;E | ✅ | `medrxiv_protocol.md` (Methods → Predictors); `configs/variables.yaml`; harmonisation code in `src/stroke/data/harmonize.py` |
| 8a | Outcome definition, time horizon, rationale | D;E | ✅ | `pre_analysis_plan.md` §5 |
| 8b | Qualifications of outcome assessors if subjective | D;E | ✅ | Outcome is self-reported "doctor told you" — no separate assessor. Stated as limitation. |
| 8c | Actions to blind outcome assessment | D;E | ✅ | Not applicable to survey self-report; explicitly stated. |
| 9a | Choice of initial predictors; pre-selection | D | ✅ | `pre_analysis_plan.md` §7; `configs/features_lowcost.yaml`, `configs/features_labs.yaml` |
| 9b | Predictor definitions, units, measurement timing | D;E | ✅ | `configs/variables.yaml` (canonical schema); protocol Table 1 |
| 9c | Qualifications of predictor assessors if subjective | D;E | ✅ | All predictors self-reported or measured per CDC SOPs; documented. |

### Sample size, missing data, analytical methods

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 10 | Sample size justification; calculation | D;E | ✅ | `reports/sample_size_calculation.md` — four Riley criteria computed under pre-data assumptions |
| 11 | Missing data handling; reasons for omission | D;E | ✅ | `pre_analysis_plan.md` §9; pipeline implements imputation inside CV folds |
| 12a | Data use (partitioning); sample-size considerations | D | ✅ | `pre_analysis_plan.md` §10; `configs/cohort.yaml`; realised splits in `data/processed/splits.json` |
| 12b | How predictors handled (transformation, rescaling, standardisation) | D | ✅ | `pre_analysis_plan.md` §11; `src/stroke/features/pipeline.py` (implemented + 13 tests) |
| 12c | Model type, rationale, building steps, hyperparameter tuning, internal validation | D | ✅ | `pre_analysis_plan.md` §11; `configs/models.yaml`; `src/stroke/models/{trees,train}.py` (Phase 6 implementation); MLflow runs in `mlruns/` |
| 12d | Heterogeneity across clusters | D;E | ✅ | No clustering by site/centre; not applicable. Stated explicitly. |
| 12e | Performance measures and plots used | D;E | ✅ | `pre_analysis_plan.md` §13 |
| 12f | Model updating (recalibration) | E | ✅ | No post-hoc recalibration performed; pre-registered frozen-model evaluation per D28. |
| 12g | For evaluation: how predictions were calculated | E | ✅ | Predictions generated via `pipe.predict_proba(X)` from serialised joblib models in `data/processed/models/` (D28). |

### Class imbalance, fairness, model output

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 13 | Class-imbalance methods; recalibration after imbalance correction | D;E | ✅ | `pre_analysis_plan.md` §11 (four-strategy comparison); pipeline implements impute → SMOTE-NC → encode → classifier per decision log D19; recalibration after SMOTE-NC will be reported per van den Goorbergh et al. 2022 (Phase 7). |
| 14 | Fairness approaches and rationale | D;E | ✅ | `pre_analysis_plan.md` §13 (subgroup AUC reporting); fairness gaps > 0.05 flagged |
| 15 | Model output (probability/classification); thresholds | D | ✅ | Probabilities; risk-tier thresholds will be defined for the simplified-score card (Phase 8) |

### Development vs. evaluation, ethics

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 16 | Differences between development and evaluation data | D;E | ✅ | BRFSS (telephone survey, self-report) → NHANES (in-person interview + MEC + labs); difference acknowledged explicitly |
| 17 | Ethics committee approval / waiver | D;E | ✅ | Public de-identified data; no further IRB required. Stated in protocol Ethics section. |

---

## OPEN SCIENCE

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 18a | Funding and role of funders | D;E | 🟡 | Placeholder in protocol Declarations — to be filled before submission |
| 18b | Conflicts of interest | D;E | 🟡 | Placeholder in protocol Declarations — to be filled before submission |
| 18c | Where the study protocol can be accessed | D;E | ✅ | This repository; `medrxiv_protocol.md` |
| 18d | Registration | D;E | 🟡 | Recommended OSF Registries deposit before data is downloaded; placeholder in protocol Abstract |
| 18e | Data availability | D;E | ✅ | All data public from CDC; URLs in protocol Data Availability section |
| 18f | Code availability | D;E | ✅ | This repository (license to be confirmed: MIT or Apache-2.0) |

---

## PATIENT AND PUBLIC INVOLVEMENT

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 19 | PPI during design, conduct, reporting, interpretation, dissemination | D;E | 🟡 | Placeholder in protocol; explicit PPI statement to be added (default: no PPI at protocol stage, with rationale) |

---

## RESULTS — to be completed at the results stage

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 20a | Participant flow diagram | D;E | ✅ | `reports/figures/cohort_flow_brfss.png`, `reports/figures/cohort_flow_nhanes.png`; counts in `data/processed/splits.json` |
| 20b | Cohort characteristics overall and by source/group | D;E | ✅ | Subgroup counts in `reports/tables/subgroup_auc.csv` (n + n_positives per age band / sex / race); full Table 1 in manuscript draft (Phase 9). |
| 20c | For evaluation: comparison of distributions vs. development data | E | ✅ | `reports/tables/eda_prevalence.csv` reports BRFSS vs NHANES distributions; weighted prevalence and age-standardised figures both reported (D8). |
| 21 | Sample size and outcome events per analysis | D;E | ✅ | Every `*.metrics.json` file in `data/processed/models/` records `n_train`, `n_positives_train`, `prevalence`. |
| 22 | Full model specification (formula, code, API) | D | ✅ | Serialised pipelines in `data/processed/models/*.joblib`; source code in `src/stroke/` is the model specification. |
| 23a | Performance estimates with CIs, including subgroups | D;E | ✅ | `reports/tables/headline_metrics.csv` + `subgroup_auc.csv` with 95% bootstrap CIs; ROC/PR/calibration figures in `reports/figures/phase7_*.png` |
| 23b | Heterogeneity in performance across clusters | D;E | ✅ | Not applicable — no centre/PSU-level clustering analysis in this design (D16 documents row-level vs PSU-level split rationale); stated. |
| 24 | Results of any model updating | E | ✅ | Not performed; pre-registered analysis used the frozen model on NHANES (D28). |

---

## DISCUSSION — to be completed at the results stage

| # | Topic | Applies | Status | Where |
|---|---|:---:|:---:|---|
| 25 | Overall interpretation including fairness | D;E | ✅ | Manuscript Discussion covers fairness (age ≥ 65 0.11 AUC gap), Framingham comparison, simplified-score honest negative result, three-tier deployment architecture |
| 26 | Limitations and effects on bias, uncertainty, generalisability | D;E | ✅ | `reports/manuscript/manuscript.md` Limitations section addresses self-report bias, Framingham coefficient gap, smoke-scale hp budget, BRFSS predictor gaps |
| 27a | Handling of poor-quality or unavailable input data in deployment | D | ✅ | Manuscript Discussion: missing-input handling via median/mode imputation documented; deployment architecture identifies which inputs are tolerable |
| 27b | User interaction with the model; required expertise | D | ✅ | Manuscript Discussion: simplified score card is field-usable by community health workers without specialised training; full ML model usable by trained data analysts |
| 27c | Next steps for future research, applicability, generalisability | D;E | ✅ | Manuscript Discussion: full-scale rerun, Framingham coefficient verification, three-tier deployment architecture (wearable AFib detection, BP variability monitoring), facial-asymmetry acute event detection — concrete pipeline outlined |

---

## Item-status summary (post Phase 4)

- **Fully addressed (✅):** 28 of 52 sub-items.
- **Partly addressed (🟡):** 6 sub-items — five are author/institutional placeholders the maintainer must fill (funding 18a, conflicts 18b, registration 18d, PPI 19, limitations expansion 26); one (clinical baseline reimplementation, item 12c) is partly addressed pending Framingham coefficient verification (see decision log D18).
- **To be completed at results stage (⬜):** 18 sub-items (most of Results and Discussion plus 12f, 12g).

The six 🟡 items are **not blockers for in-flight progress** but D18 (Framingham coefficient verification) IS a blocker for declaring Phase 4 fully complete. Code structure is ready; verified coefficient values are the missing input.

This map will be re-walked and re-committed at the end of each subsequent phase. By the end of Phase 9, every sub-item should be ✅.

---

## Document authority

Two documents in this project describe the study design. Their roles:

- **`reports/pre_analysis_plan.md`** — the **authoritative** in-repo pre-registration document. Amendments go here, tracked in §19. This is the version compared against actual analysis behaviour.
- **`../medrxiv_protocol.md`** — the **publication artifact** for medRxiv deposition. It is generated from the pre-analysis plan plus the literature review and TRIPOD+AI checklist.

If the two ever conflict, `pre_analysis_plan.md` wins. The medRxiv version is republished from the pre-analysis plan on demand.
