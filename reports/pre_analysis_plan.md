# Pre-Analysis Plan

**Study title.** Low-Cost Screening Models for Early Identification of Stroke Risk Using Public Health Datasets

**Plan version.** 1.0 — frozen 2026-06-18 (commit this file *before* any data is downloaded or inspected; subsequent changes go through the Amendments section below with a new version number).

**Plan author(s).** [PLACEHOLDER — lead investigator, supervisor]

**Purpose of this document.** This pre-analysis plan locks the design before data inspection. It is the reference against which the eventual results paper is judged: any analysis not specified here is explicitly post-hoc and will be labelled as such in the manuscript. The plan corresponds to TRIPOD+AI item 18c (protocol) and provides the substantive content that an OSF registration (item 18d) would archive.

---

## 1. Research question

Can prevalent self-reported stroke be predicted in the United States adult population using only low-cost, routinely collected demographic, lifestyle, and basic clinical predictors with discrimination at least equal to the Revised Framingham Stroke Risk Profile (RFSRP), and can such a model be distilled into a deployable integer-point screening score without unacceptable loss of discrimination?

## 2. Primary and secondary objectives

**Primary objective.** Develop and externally validate machine learning models predicting prevalent stroke using a pre-specified low-cost predictor set; benchmark discrimination, calibration, and reclassification against the RFSRP.

**Secondary objectives.**

1. Quantify incremental gain from adding laboratory predictors (total cholesterol, HDL cholesterol, HbA1c, serum creatinine).
2. Compare four class-imbalance handling strategies on identical splits.
3. Assess subgroup performance by age band, sex, and self-reported race.
4. Derive an integer-point simplified screening score and quantify its performance relative to the full low-cost logistic regression model.

## 3. Pre-specified hypotheses

- **H1.** The best low-cost ML model will achieve ROC-AUC ≥ 0.75 on the held-out BRFSS test set and ≥ 0.70 on external NHANES validation, with PR-AUC superior to the RFSRP at a one-sided α = 0.05.
- **H2.** The lab-augmented tier will improve internal ROC-AUC by less than 0.04 in absolute terms over the low-cost tier (i.e., the low-cost-only model captures most of the available discrimination).
- **H3.** The integer-point simplified score will lose no more than 0.03 ROC-AUC relative to the full low-cost logistic model on the held-out BRFSS test set.

## 4. Data sources

- **Development cohort.** BRFSS annual files for 2021, 2022, 2023 (combined).
- **External validation cohort.** NHANES pre-pandemic 2017–March 2020 file, plus NHANES cycle L (2021–2023) when the relevant component files are released.

Both datasets are publicly available from the U.S. Centers for Disease Control and Prevention.

## 5. Outcome

The outcome is **prevalent self-reported physician-diagnosed stroke**, encoded as:

- BRFSS: `CVDSTRK3 = 1` → outcome positive; `2` → negative; `7`/`9` → missing.
- NHANES: `MCQ160F = 1` → positive; `2` → negative; `7`/`9`/refusal/missing → missing.

The outcome is binary. The prediction horizon is **cross-sectional** (presence of physician-diagnosed stroke at survey time), not a future event; this is documented as a limitation.

## 6. Eligibility — inclusion / exclusion

**Inclusion.**

- Adults aged ≥ 18 years.

**Exclusion (primary-prevention sub-cohort).**

- Self-reported prior myocardial infarction (BRFSS `CVDINFR4`; NHANES `MCQ160E`).
- Self-reported prior coronary heart disease (BRFSS `CVDCRHD4`; NHANES `MCQ160C`).
- Pregnancy (NHANES only).
- Missing outcome variable.

**Pre-specified sensitivity cohort.** Adults aged ≥ 40 years (the age stratum where stroke incidence rises sharply).

## 7. Predictors — pre-specified tiers

**Tier A — Low-cost (primary).** age, sex, race/ethnicity, body mass index, self-reported hypertension, self-reported diabetes, smoking status, heavy alcohol use, physical activity, education, income, self-reported general health.

**Tier B — Low-cost + labs (secondary, NHANES only).** Tier A plus total cholesterol, HDL cholesterol, HbA1c, serum creatinine.

Canonical-to-source variable mapping is fixed in `configs/variables.yaml` and committed with this plan. No predictors will be added to either tier after this plan is frozen.

## 8. Sample size justification

Sample size adequacy for prediction model development will be assessed against the four Riley et al. 2019 criteria. With expected stroke prevalence ≈ 3% in BRFSS and combined development sample of n > 1,000,000 across cycles 2021–2023, all four criteria are exceeded for the predictor counts in both tiers. The explicit Riley calculation will be reported in the Phase 2 EDA notebook before training begins.

## 9. Missing data

**Primary strategy.** Median imputation for continuous variables and modal imputation for categorical variables, applied *inside* the cross-validation loop to prevent leakage. Don't-know / refused codes (7, 9, 77, 99) are converted to missing before imputation.

**Sensitivity strategy.** Multiple imputation by chained equations (MICE) on the same splits; primary results stand if and only if substantive conclusions are unchanged under MICE.

Each predictor's missingness rate will be reported in Table 2 of the manuscript.

## 10. Splits

- **Internal.** Stratified 80/20 train/test split on BRFSS. 5-fold stratified cross-validation inside the training set for hyperparameter selection. The held-out 20% test set is touched **once**, at the end of model selection.
- **External.** BRFSS-trained low-cost model scored on NHANES.
- **Temporal sensitivity.** Train on BRFSS 2021 + 2022; test on BRFSS 2023.

Random seed: `2026` (fixed in `configs/cohort.yaml`).

## 11. Modelling

**Estimators.** Penalised logistic regression (saga solver), random forest, XGBoost.

**Hyperparameter tuning.** 50-iteration RandomizedSearchCV, search spaces fixed in `configs/models.yaml`, scoring on average precision (PR-AUC), 5-fold stratified CV.

**Selection metric.** Average precision (PR-AUC), chosen for informativeness under heavy class imbalance.

**Class-imbalance strategies (pre-specified comparison).**

1. None.
2. Class-weight balanced.
3. SMOTE-NC.
4. Decision-threshold tuning on the validation PR curve.

Each strategy × estimator × tier is one of 24 logged runs.

## 12. Clinical baseline

The Revised Framingham Stroke Risk Profile (Dufouil et al. 2017) is reimplemented as a fixed-coefficient sex-specific logistic model and validated against a published worked example before use. The original 1991 FSRP is a secondary sensitivity baseline. Every reported AUC table will include an RFSRP column.

## 13. Performance metrics

**Primary.** ROC-AUC (with DeLong 95% CI) and PR-AUC (with 1000-bootstrap 95% CI) on the held-out BRFSS test set.

**Secondary.**

- Sensitivity at 90% specificity.
- Brier score and calibration plot.
- Continuous NRI and IDI vs. RFSRP.
- ROC-AUC and PR-AUC on NHANES (external validation).
- Subgroup ROC-AUC by age band (< 45, 45–64, ≥ 65), sex, and self-reported race. AUC gaps > 0.05 versus overall are flagged.

**No other metrics** will appear on the headline table. Additional metrics, if reported, are post-hoc and clearly labelled.

## 14. Interpretability

SHAP (TreeSHAP) on the best tree model: global summary, top-10 dependence plots, beeswarm stratified by sex and by age band. No other interpretability outputs are pre-specified.

## 15. Simplified score — pre-registered acceptance bar

A simplified integer-point score will be derived from the low-cost logistic regression model via Sullivan-style rounding after discretising age (10-year bands) and BMI (WHO categories).

**Acceptance bar.** Absolute ROC-AUC loss ≤ 0.03 versus the full low-cost logistic model on the held-out BRFSS test set.

If the bar is missed, the score is reported as a **negative result** in the manuscript; we will not retroactively widen the score to meet the bar.

## 16. Software, seeds, reproducibility

Python 3.11. Packages and versions pinned in `pyproject.toml`. Random seeds fixed in `configs/cohort.yaml` and `configs/models.yaml`. MLflow logs every fit. The full pipeline reproduces via `make all` on a clean checkout.

## 17. Reporting

The eventual results paper will follow the TRIPOD+AI 2024 checklist and will include a completed checklist as supplementary material. Risk of bias will be self-assessed using PROBAST. If the simplified score is framed as a diagnostic instrument, STARD 2015 reporting will apply to that section.

## 18. Ethics

Both data sources are publicly available and fully de-identified. No additional institutional ethics clearance is required for the secondary analysis. The intended use of the resulting models is screening support in research/educational settings, not clinical decision-making.

## 19. Amendments

All amendments to this plan must (a) be added to the Amendments table below before the corresponding analysis is run, (b) include the date, version bump, the change, and the reason, and (c) be committed to git history.

| Date | Version | Change | Reason | Amender |
|---|---|---|---|---|
| 2026-06-18 | 1.0 | Initial pre-analysis plan frozen. | — | [PLACEHOLDER] |

---

## Pre-registration commitment

By committing this file to the project repository, the authors commit to (i) treating any analysis not pre-specified above as post-hoc, (ii) reporting the simplified-score result honestly even if the acceptance bar is missed, and (iii) releasing the analytic code openly regardless of the outcome.
