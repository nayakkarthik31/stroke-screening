# PROBAST Self-Audit — Design Stage

Reference: Wolff RF, et al. PROBAST: a tool to assess the risk of bias and applicability of prediction model studies. *Ann Intern Med* 2019;170(1):51–58.

This is a **design-stage** self-audit: every signalling question whose answer depends only on the protocol (not on training results) is answered here. Questions whose answer depends on observed model behaviour are flagged ⏳ and re-answered at the end of Phase 7.

Each signalling question is rated: Yes (low concern), Probably yes, Probably no, No (high concern), or No information. The domain rating is the worst signalling-question rating in that domain.

---

## Domain 1 — Participants

| # | Question | Rating | Justification |
|---|---|:---:|---|
| 1.1 | Were appropriate data sources used (e.g., cohort, RCT, or nested case-control)? | Yes | BRFSS and NHANES are nationally representative complex-survey cohorts maintained by the CDC; widely used for epidemiological prediction work. |
| 1.2 | Were all inclusions and exclusions of participants appropriate? | Yes | Eligibility (adults ≥ 18, missing-outcome drop, primary-prevention exclusions for prior MI/CHD, pregnancy) is pre-specified in `pre_analysis_plan.md` §6 and `configs/cohort.yaml`. |

**Domain 1 rating — Risk of bias: LOW. Applicability: LOW.**

---

## Domain 2 — Predictors

| # | Question | Rating | Justification |
|---|---|:---:|---|
| 2.1 | Were predictors defined and assessed in a similar way for all participants? | Yes | Predictors are drawn from standardized CDC questionnaires with cycle-stable definitions; the canonical mapping in `configs/variables.yaml` enforces consistency across BRFSS cycles and across BRFSS→NHANES. |
| 2.2 | Were predictor assessments made without knowledge of outcome data? | Yes | Self-report survey: respondents are asked predictor questions in a single interview session without reference to the outcome variable; outcome leakage into predictor encoding is therefore not possible. |
| 2.3 | Are all predictors available at the time the model is intended to be used? | Yes | All Tier A predictors are routinely available in primary care or community health-worker settings. Tier B predictors require labs; the lab-augmented tier is reported separately for exactly this reason. |

**Domain 2 rating — Risk of bias: LOW. Applicability: LOW.**

---

## Domain 3 — Outcome

| # | Question | Rating | Justification |
|---|---|:---:|---|
| 3.1 | Was the outcome determined appropriately? | **Probably no** | Outcome is self-reported "doctor told you you had stroke" rather than physician-adjudicated or registry-linked. This is the single largest residual risk-of-bias concern and is acknowledged in the protocol Strengths and Limitations section. |
| 3.2 | Was a pre-specified or standard outcome definition used? | Yes | `CVDSTRK3` (BRFSS) and `MCQ160F` (NHANES) are standard CDC variable definitions used in published epidemiological work. |
| 3.3 | Were predictors excluded from the outcome definition? | Yes | None of the planned predictors enter the outcome definition. |
| 3.4 | Was the outcome defined and determined in a similar way for all participants? | Yes | Identical questionnaire wording across cycles and across BRFSS / NHANES. |
| 3.5 | Was the outcome determined without knowledge of predictor information? | Probably yes | Self-report; no separate adjudicator. The respondent could in principle conflate predictor and outcome (e.g., a person reporting hypertension may be more likely to recall a stroke diagnosis), but the survey instrument separates the two question blocks. |
| 3.6 | Was the time interval between predictor assessment and outcome determination appropriate? | **Probably no** | Cross-sectional design: predictors and outcome are measured simultaneously. The "prediction" is therefore of prevalent stroke rather than incident stroke. This is documented as a limitation; the project is reframed as a screening-support model rather than a true risk-prediction model. |

**Domain 3 rating — Risk of bias: HIGH (3.1 and 3.6). Applicability: LOW.**

**Mitigations.**

- Frame the deliverable as *screening support* (identifying individuals with undiagnosed stroke risk profiles), not *incident-event prediction*.
- Use NHANES external validation specifically because NHANES combines self-report with measured clinical variables, partially triangulating self-report accuracy.
- Discuss self-report bias explicitly in the Discussion of the results paper; cite published BRFSS validation studies of self-reported chronic conditions for context.

---

## Domain 4 — Analysis

| # | Question | Rating | Justification |
|---|---|:---:|---|
| 4.1 | Were there a reasonable number of participants with the outcome? | Yes | Expected events ≈ 30,000 (BRFSS 2021–23 combined, prevalence ≈ 3%, n ≈ 1.2M). See `sample_size_calculation.md` for the Riley criteria computation. |
| 4.2 | Were continuous and categorical predictors handled appropriately? | Yes | Continuous predictors are not dichotomised. Categorical handling differs between linear and tree models (one-hot vs. native), as specified in `configs/features_lowcost.yaml` and the pipeline factory. |
| 4.3 | Were all enrolled participants included in the analysis? | Yes | Exclusions are pre-specified; the cohort flow diagram (CONSORT-style) accounts for every drop. |
| 4.4 | Were participants with missing data handled appropriately? | Yes | Imputation inside the CV loop (primary); MICE sensitivity (secondary); explicit per-predictor missingness reporting. |
| 4.5 | Was selection of predictors based on univariable analysis avoided? | Yes | Predictor set is pre-specified in the protocol before any data is inspected; no univariable screening. |
| 4.6 | Were complexities in the data accounted for appropriately? | Yes | BRFSS / NHANES complex survey weights are applied where the model family supports `sample_weight`; weighted and unweighted sensitivity for Random Forest. |
| 4.7 | Were relevant model performance measures evaluated appropriately? | Yes | Discrimination (ROC-AUC, PR-AUC) and calibration (Brier, reliability) both reported, per TRIPOD+AI item 12e. |
| 4.8 | Were model overfitting and optimism in model performance accounted for? | ⏳ | 5-fold stratified CV with held-out test set and external NHANES validation are specified; bootstrap optimism correction will be added if the gap between apparent and CV performance exceeds 0.02. Re-rate at Phase 7. |
| 4.9 | Do predictors and their assigned weights in the final model correspond to the results from multivariable analysis? | ⏳ | Re-rate at Phase 7 (depends on observed coefficients and the simplified-score rounding). |

**Domain 4 rating — Risk of bias: LOW at design stage; two questions pending (4.8, 4.9) for Phase 7.**

---

## Overall Risk-of-Bias Summary

| Domain | Risk of bias | Applicability |
|---|:---:|:---:|
| Participants | LOW | LOW |
| Predictors | LOW | LOW |
| **Outcome** | **HIGH** | LOW |
| Analysis | LOW (design stage) | LOW |
| **Overall** | **HIGH (driven by Outcome domain)** | LOW |

The HIGH risk-of-bias verdict on the Outcome domain is the honest characterisation of any self-report-based, cross-sectional stroke prediction study. We do not attempt to hide this; we reframe the deliverable accordingly (screening support rather than incident-event prediction) and triangulate via NHANES external validation. This rating will appear verbatim in the Limitations section of the results paper.

This audit will be re-run and re-committed at the end of Phase 7.

---

## Phase 2 re-rating addendum

After ingestion and EDA (Phase 2), the following signalling questions are updated:

| # | Re-rating | Justification |
|---|:---:|---|
| 1.1 | Yes (LOW) | BRFSS combined 2021-2023 yields n = 1,290,683 (verified). NHANES cycle L yields 7,785 adults with known outcome (verified). Both nationally representative samples as expected. |
| 1.2 | Yes (LOW) | Eligibility filter applied at ingest level produces expected drops (1,429 missing-outcome rows in BRFSS; 368 missing-outcome rows in NHANES adults). |
| 2.1 | Yes (LOW) | Confirmed via the EDA missingness heatmap — predictor missingness is consistent across cycles and roughly consistent between BRFSS and NHANES for shared predictors. |
| 3.1 | Probably no (HIGH) | Unchanged. Self-report remains the residual risk. EDA directional ORs against published literature confirm the outcome is at least directionally trustworthy. |
| 3.6 | Probably no (HIGH) | Unchanged — cross-sectional design. |
| 4.1 | Yes (LOW) | Confirmed: 44,094 events in BRFSS; vastly exceeds EPP guidance. See updated `sample_size_calculation.md` Phase 2 addendum. |

**Overall risk-of-bias rating remains HIGH (Outcome domain) / LOW everywhere else.**

Phase 2 EDA produced one additional reassurance: every Tier A predictor has a
directionally correct univariate OR vs. published U.S. stroke literature
(`decision_log.md` D12), making it unlikely that the harmonisation has introduced
systematic encoding bugs.

---

## Phase 3 re-rating addendum

After cohort construction and stratified split (Phase 3), the following signalling
questions are updated:

| # | Re-rating | Justification |
|---|:---:|---|
| 1.2 | Yes (LOW) | Eligibility filter executed against realised data: 26,465 minors / missing-age, 3,821 missing-outcome, 69,841 prior-MI, 39,166 prior-CHD drops in BRFSS — all matching pre-specified rules. See `data/processed/splits.json`. Flow diagrams committed in `reports/figures/cohort_flow_brfss.png` and `cohort_flow_nhanes.png`. |
| 4.3 | Yes (LOW) | CONSORT-style flow diagram accounts for every excluded row at every filter; no silent drops. |
| 4.6 | Probably yes (LOW) | Survey complexity (PSU, stratum, weight) is preserved in the split parquets. Row-level stratified split is the deliberate choice (decision log D16); PSU-cluster sensitivity is pre-registered as a Phase 7 follow-up if reviewers request it. Weights are not used in primary discrimination metrics after the split (D17). |
| 4.4 | Yes (LOW) | Missing data are documented per predictor in `reports/tables/eda_missingness.csv`. Imputation strategy fires only inside the CV loop (Phase 5), preventing leakage into the test set. |

**Overall risk-of-bias rating remains HIGH (Outcome domain) / LOW everywhere else.**
