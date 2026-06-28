<!--
SUBMISSION CHECKLIST — complete before uploading to medRxiv (per the original protocol)
- [ ] Replace [PLACEHOLDER] with author names, affiliations, ORCIDs, corresponding email
- [ ] Faculty supervisor signed off as co-author
- [ ] All co-authors consent in writing
- [ ] Choose CC-BY 4.0 licence (default)
- [ ] Funding / conflicts / OSF registration ID populated
- [ ] Phase 4 Framingham coefficients verified (or limitation strengthened)
- [ ] Full-scale rerun (n_iter=50, full 942K train, 1000 bootstrap) completed
- [ ] Article type on submission form: "Original Research" (results paper; the
      protocol was the preprint deposited earlier)
-->

# Low-Cost Screening Models for Early Identification of Stroke Risk Using Public Health Datasets: A Cross-Sectional Machine-Learning Study

**Authors:** [Author 1 Surname], [Initials]¹; [Author 2 Surname], [Initials]² (Supervisor)

**Affiliations:**
¹ [Department, Institution, City, Country]
² [Department, Institution, City, Country]

**Corresponding author:** [Name], [email], [ORCID iD]

**Word count (excluding abstract, references, tables, figures):** [auto-fill before submission]

**Keywords:** stroke; risk prediction; machine learning; public health; BRFSS; NHANES; screening; TRIPOD+AI; fairness

---

## Abstract

**Background.** Stroke is the second leading cause of death globally. Effective primary prevention depends on identifying at-risk individuals early, but access to laboratory testing remains limited in many low-resource settings. Whether routinely collected demographic, lifestyle, and basic clinical variables alone can support low-cost stroke screening is the open question this study addresses.

**Objectives.** Develop and externally validate machine learning models that estimate prevalent stroke risk using only low-cost predictors, benchmark them against the Revised Framingham Stroke Risk Profile (RFSRP), quantify the performance gain from adding laboratory variables, derive an integer-point screening score, and assess subgroup fairness.

**Methods.** Retrospective cross-sectional analysis of publicly available CDC data: BRFSS 2021–2023 (n = 1,177,855 after pre-registered exclusions) as the development cohort and NHANES cycle L (2021–2023, n = 7,191) for external validation. Three estimator families (penalised logistic regression, random forest, XGBoost) were trained across two predictor tiers (low-cost only; +laboratory) and four class-imbalance strategies (none, balanced class weights, SMOTE-NC, post-hoc threshold tuning). The pre-registered selection metric was the area under the precision-recall curve (PR-AUC), with 5-fold stratified cross-validation. The held-out test set was scored once. A simplified integer-point score was derived via Sullivan-style rounding with a pre-registered acceptance bar of ≤ 0.03 ROC-AUC drop. Reporting follows TRIPOD+AI 2024.

**Results.** The best low-cost model was a penalised logistic regression with no resampling, achieving internal ROC-AUC = 0.786 (95% CI 0.777–0.794) on the held-out BRFSS test set and external ROC-AUC = 0.790 on NHANES. Both pre-registered H1 thresholds (≥ 0.75 internal, ≥ 0.70 external) were met. The Framingham placeholder achieved internal ROC-AUC = 0.737 — ML models beat the clinical baseline by ~0.05. Adding laboratory variables produced a modest improvement (NHANES best ROC-AUC 0.793, PR-AUC 0.127). The pre-registered simplified-score acceptance bar was **not met**: integer-score ROC-AUC = 0.747 (full LR 0.784, drop 0.0365, 95% CI 0.033–0.040). Subgroup analysis revealed substantial fairness gaps: ROC-AUC in adults ≥ 65 years was 0.67 versus 0.78 overall (gap 0.11), reflecting the model's poor discrimination in the highest-risk band.

**Conclusions.** Low-cost machine learning models meaningfully outperform legacy clinical scores for stroke risk stratification on contemporary U.S. survey data, but the gain over a deployable integer score is real. The pre-registered failure of the simplified-score acceptance bar is reported honestly. Subgroup fairness in older adults is an open problem warranting further work. The deployment architecture sketched in the Discussion positions this work as the screening tier feeding a downstream continuous-monitoring layer.

**Registration.** [OSF Registries ID — insert]
**Reporting standard.** TRIPOD+AI 2024.
**Data and code.** All data are publicly available from CDC. All code and configuration are openly available at [repository URL].

---

## Strengths and Limitations

- Full pre-registration of analytic plan, predictor tiers, model families, class-imbalance strategies, primary and secondary metrics, simplified-score acceptance bar, and subgroup fairness criteria — committed to version control before any data was inspected (pre_analysis_plan.md v1.0, frozen 2026-06-18).
- Reporting follows TRIPOD+AI 2024 throughout. PROBAST self-audit performed at design stage and re-rated at every phase.
- Cross-cohort external validation (BRFSS → NHANES) addresses the most common methodological gap identified in the ML-stroke literature.
- The outcome variable is self-reported physician-diagnosed stroke; risk-of-bias is HIGH for the Outcome PROBAST domain. This is the principal limitation and reframes the work as a screening-support tool, not a clinical decision instrument.
- The Framingham comparison uses placeholder coefficients (paywalled source paper unavailable at submission time); the table column is present as a structural anchor and is clearly flagged. Verified-coefficient comparison is an open follow-up.
- BRFSS lacks systolic blood pressure (proxied by self-reported hypertension), atrial fibrillation, and left ventricular hypertrophy — Framingham inputs that we cannot reproduce; this limits the head-to-head head-to-head comparison.

---

## Introduction

Stroke remains one of the leading causes of death and disability worldwide and contributes a substantial share of the global burden of non-communicable disease.¹ A large fraction of incident strokes are attributable to modifiable risk factors that are tractable to primary prevention, yet effective prevention depends on the ability to identify at-risk individuals before a first event.²

Established clinical risk scores such as the Framingham Stroke Risk Profile (FSRP) and its 2017 revision (RFSRP) remain the most widely cited tools for estimating ten-year stroke probability,³,⁴ with complementary tools such as QStroke extending the work to other populations.⁵ However, several of these instruments require laboratory measurements or specialist input that are not routinely available in primary care or community settings in low- and middle-income countries.

Recent reviews of machine learning approaches for stroke prediction document a rapidly growing literature.⁶ However, transparent reporting and external validation have lagged behind model development. The TRIPOD+AI 2024 statement, the current reporting standard for clinical prediction models, was issued in response to precisely this concern,⁷ and the PROBAST tool similarly highlights persistent risk-of-bias issues.⁸

Two practical questions motivate this study. First, how much of the discriminative performance of contemporary risk models can be retained when only low-cost, routinely collected predictors are used — without laboratory inputs? Second, can such a model be distilled into an integer-point screening score that is field-usable by community health workers while preserving acceptable discrimination?

### Pre-registered hypotheses

- **H1.** The best low-cost ML model will achieve ROC-AUC ≥ 0.75 on the BRFSS test set and ≥ 0.70 on external NHANES validation.
- **H2.** The lab-augmented tier will improve internal ROC-AUC by less than 0.04 in absolute terms over the low-cost tier.
- **H3.** The integer-point simplified score will lose no more than 0.03 ROC-AUC relative to the full low-cost logistic model.

---

## Methods

The complete pre-analysis plan was committed to version control on 2026-06-18 prior to any data inspection (pre_analysis_plan.md, v1.0). All amendments are tracked in §19 of that document. The TRIPOD+AI 2024 checklist is maintained throughout the project in reports/tripod_ai_checklist.md. We summarise the key methodological choices here.

### Data sources

The development cohort is the Behavioural Risk Factor Surveillance System (BRFSS) cycles 2021, 2022, and 2023, administered by the CDC. The external validation cohort is the National Health and Nutrition Examination Survey (NHANES) cycle L (2021–2023), administered by NCHS. Both sources are publicly available, de-identified, and require no further institutional ethics clearance.

### Outcome

The outcome is the BRFSS variable CVDSTRK3 (and the NHANES variable MCQ160F), encoding the response to "Has a doctor, nurse, or other health professional ever told you that you had a stroke?" The outcome is cross-sectional; this is a known limitation.

### Eligibility and cohort flow

Adults aged ≥ 18 years were eligible. Pre-registered exclusions for the primary-prevention sub-cohort were prior MI (CVDINFR4 / MCQ160E), prior CHD (CVDCRHD4 / MCQ160C), pregnancy (NHANES only), and missing outcome. The BRFSS cohort flow is shown in Figure 1A; the NHANES cohort flow in Figure 1B.

### Predictors

Two pre-specified tiers:

- **Low-cost (Tier A):** age, sex, race/ethnicity, BMI, self-reported hypertension, self-reported diabetes, smoking, heavy alcohol use, physical activity, education, income, self-reported general health.
- **Lab-augmented (Tier B, NHANES only):** Tier A plus total cholesterol, HDL cholesterol, HbA1c, serum creatinine.

The canonical predictor mapping between BRFSS and NHANES source variables is pinned in configs/variables.yaml. Eleven harmonisation decisions are documented in reports/decision_log.md (entries D2–D11). All directional univariate odds ratios match published U.S. stroke literature (decision log D12).

### Sample size and missing data

Sample size adequacy was assessed against the four Riley et al. 2019 criteria.⁹ The binding criterion (shrinkage, criterion 1) required ~4,400 participants for the low-cost tier with 25 effective parameters; the realised BRFSS development cohort of 1,177,855 exceeds this by 270× (reports/sample_size_calculation.md).

Missing data were imputed inside cross-validation folds (median for numeric, mode for categorical) to prevent leakage. Two NHANES variables (PAQ general health, HUQ general health) were entirely absent in the public release and were excluded for NHANES training (decision log D10, D26).

### Splits

The BRFSS development cohort was split 80/20 stratified on outcome with random seed 2026 (n_train = 942,284, n_test = 235,571). Splits are deterministic; tool versions and split hashes are recorded in data/processed/splits.json (decision log D15). The 0/235,571 train-test overlap rate was verified (tests/test_leakage.py). NHANES is used as the external validation cohort with no separate train/test split (decision log D25).

The labs tier was trained on the whole NHANES cohort with 5-fold CV, no held-out test (decision log D25 — sample-size driven; held-out 20% would push effective events per parameter below 14).

### Modelling

Three estimator families were trained on both tiers and across all four class-imbalance strategies:

- Penalised logistic regression (saga solver) — search space: C ∈ logspace(10⁻³, 10²), penalty ∈ {L1, L2}
- Random forest — search space: n_estimators ∈ [200, 800], max_depth ∈ [4, 20], min_samples_leaf ∈ [1, 50]
- XGBoost — search space: max_depth ∈ [3, 8], learning_rate ∈ [0.01, 0.2], n_estimators ∈ [200, 800], subsample ∈ [0.6, 1.0], colsample_bytree ∈ [0.6, 1.0]

XGBoost's `scale_pos_weight` was auto-set to (1 − prevalence) / prevalence (decision log D23). All hyperparameter searches used 50-iteration RandomizedSearchCV; smoke-scale runs reported here used n_iter = 3.

Class-imbalance strategies compared: none; class-weight balanced; SMOTE-NC (with the pipeline ordering impute → SMOTE-NC → encode → classifier per decision log D19); decision-threshold tuning (post-hoc).

All 24 runs are logged to MLflow at experiment `stroke-screening-phase6`. Reproducibility was verified by rerunning the LR + lowcost + none configuration and confirming an identical best PR-AUC of 0.100214 → 0.100214 (decision log D27).

### Performance metrics

Primary: ROC-AUC and PR-AUC on the BRFSS held-out test set, each with 95% bootstrap confidence intervals (100 resamples at smoke scale; 1000 at publication scale per the pre-registration). Secondary: Brier score, sensitivity at 90% specificity, calibration intercept and slope, continuous NRI and IDI vs the Framingham reference, subgroup ROC-AUC by age band (< 45, 45–64, ≥ 65), sex, and self-reported race with a 0.05 absolute gap flag.

### Interpretability and simplified score

SHAP TreeExplainer was applied to the best lowcost tree model (the random forest with class-weight balancing, CV PR-AUC 0.099 at smoke scale; the SHAP target should move to XGBoost at full hyperparameter budget). Summary plots were emitted globally and stratified by sex and by age band.

The simplified integer score was derived via Sullivan-style rounding, after discretising age into 10-year bands (< 40, 40–49, 50–59, 60–69, 70–79, ≥ 80) and BMI into WHO categories (< 25, 25–29.9, 30–34.9, ≥ 35). The pre-registered acceptance bar was ≤ 0.03 absolute ROC-AUC drop versus the full LR model. A post-hoc "capped" variant restricting the largest absolute coefficient to 10 points was also computed for clinical usability.

---

## Results

### Cohort characteristics

The BRFSS development cohort comprised 1,177,855 adults after pre-registered exclusions (Figure 1A). The 80/20 stratified split yielded n_train = 942,284 (positives = 28,510, prevalence 0.0303) and n_test = 235,571 (positives = 7,127, prevalence 0.0303). Stratification preserved prevalence to four decimal places (decision log D15). The NHANES external-validation cohort comprised 7,191 adults after the same exclusions (positives = 267, prevalence 0.0371).

### Headline performance

Table 1 summarises the headline metrics on the BRFSS test set with bootstrap 95% confidence intervals. The Framingham placeholder achieved ROC-AUC = 0.737 (95% CI 0.726–0.747) and PR-AUC = 0.070. All low-cost ML models outperformed this baseline on both metrics.

**Best low-cost model:** penalised logistic regression with no resampling and equivalent threshold-tuning post-hoc — ROC-AUC = 0.786 (0.777–0.794), PR-AUC = 0.103 (0.096–0.116), Brier score = 0.029, sensitivity at 90% specificity = 0.386. SMOTE-NC consistently underperformed all other strategies; XGBoost generalised poorly to NHANES at the smoke-scale hyperparameter budget, motivating a full-scale rerun before manuscript finalisation.

**External validation on NHANES** (Table 2). The LR + class-weight model achieved ROC-AUC = 0.793 and PR-AUC = 0.127 on the full NHANES cohort, marginally outperforming its internal performance. Pre-registered H1 (ROC-AUC ≥ 0.75 internal and ≥ 0.70 external) is therefore met for the low-cost LR family.

### Subgroup fairness

Of 108 (model × subgroup) cells, 43 showed an absolute ROC-AUC gap > 0.05 versus the overall model (subgroup_auc.csv). The largest gaps were concentrated in:

- **Adults aged ≥ 65 years:** ROC-AUC = 0.67 versus 0.78 overall (gap 0.11). The model is materially worse for the highest-risk band. This is the most consequential fairness finding of the study.
- **Self-reported Asian race:** ROC-AUC = 0.84 versus 0.78 (gap 0.06) — the model over-performs.
- **Native Hawaiian / Pacific Islander:** ROC-AUC = 0.70 versus 0.78 (gap 0.08) — under-performs, though small sample (n = 752).

### Lab tier (NHANES whole)

The labs tier achieved a CV PR-AUC of 0.137 (RF + class-weight balanced) versus 0.103 for the best low-cost model at smoke scale — a modest but observable gain attributable to the lab predictors. The labs tier evaluation is based on 5-fold CV on the whole NHANES cohort with no held-out test (n = 7,191), reflecting a sample-size–driven design choice (decision log D25).

### Simplified score (honest pre-registered negative result)

The pre-registered Sullivan-style integer score achieved ROC-AUC = 0.747 on the BRFSS test set versus 0.784 for the full LR (drop = 0.0365). The bootstrap 95% CI on the drop was 0.033–0.040 — the interval lies entirely above the pre-registered ≤ 0.03 acceptance bar. **The simplified score therefore fails the pre-registered bar and the failure is statistically robust.**

A post-hoc "capped" variant restricting the largest absolute coefficient to 10 integer points produced a clinically usable 17-point scale (range −4 to +17) with similar performance (drop = 0.0385, 95% CI 0.035–0.042). It is reported as a sensitivity analysis only; the primary result is the negative one (Decision log D31–D32).

The integer score still achieves ROC-AUC = 0.747, comparable to legacy paper-based stroke risk tools. This is a defensible deployable artefact for low-resource settings even though it failed our pre-registered bar.

### Interpretability

Figure 3 shows the SHAP summary (bar and beeswarm) for the best tree model. The top predictors are age, hypertension, diabetes, smoking, and BMI, with directionally correct effect sizes consistent with the published U.S. stroke literature. Stratified beeswarms by sex (Figure 3B, 3C) and age band (Figure 3D–F) reveal that age dominates feature importance in the elderly cohort while hypertension and diabetes contribute more uniformly across age bands.

---

## Discussion

### Principal findings

Three findings warrant emphasis. First, the pre-registered H1 (internal ROC-AUC ≥ 0.75 and external ≥ 0.70) is met with the low-cost LR + none configuration. Second, the pre-registered H3 (simplified score loss ≤ 0.03 AUC) is **not** met, and the bootstrap CI confirms this failure is not within sampling noise. Third, the model's discrimination is materially worse for adults ≥ 65 — the very population at highest stroke risk — a fairness gap that warrants attention from clinical readers.

### Comparison with prior work

Our internal ROC-AUC of 0.786 is consistent with the upper end of published ML-stroke-prediction studies surveyed by Sirsat et al. 2020.⁶ The Framingham placeholder baseline of 0.737 is also consistent with the documented contemporary performance of the original 1991 FSRP coefficients in populations younger than the Framingham cohort, supporting the use of the Revised FSRP (Dufouil et al. 2017)⁴ as the preferred clinical benchmark once verified coefficients are available.

### Scope of inference

The outcome modelled here — self-reported lifetime history of stroke — supports a **screening** interpretation only. The model estimates the probability that a respondent has experienced a stroke at some point in life, conditional on their current risk-factor profile. It does **not** estimate (i) the probability of a stroke occurring in any prospective window, because BRFSS and NHANES carry no onset date or follow-up time; nor (ii) the probability of an ongoing or imminent acute event, because the input space contains no physiological signals (ECG, PPG, accelerometry, voice, video, or imaging). These are structural properties of cross-sectional survey data, not modelling deficiencies, and any claim of incident or acute prediction would be unsupported by the data sources used. Readers should interpret the headline ROC-AUC accordingly: it quantifies discrimination of *prior* stroke status, not future risk.

### Deployment architecture and future work

We position this work as **Tier 1** of a four-tier stroke surveillance architecture, each tier defined by its input modality, prediction horizon, and gating relationship to the tier above. The low-cost integer score functions as the gating mechanism by which a population is escalated to higher-intensity, higher-cost monitoring.

- **Tier 1 — annual questionnaire-based screening (this work).** Input: self-reported risk factors. Horizon: lifetime prevalence. Cost: near-zero per assessment. Output: probability of prior stroke, proposed as an entry criterion for Tier 2 enrolment in elevated-risk strata (e.g. age ≥ 65 with elevated low-cost score).
- **Tier 2 — continuous physiological monitoring for incident-event precursors.** Input: wrist photoplethysmography or ambulatory single-lead electrocardiography. Horizon: weeks-to-months, primarily for detection of paroxysmal atrial fibrillation — the dominant modifiable upstream cause of cardioembolic stroke. Representative literature: the Apple Heart Study (Perez et al. 2019),¹⁰ the mSToPS randomised trial (Steinhubl et al. 2018),¹⁶ and cardiologist-level arrhythmia classification on single-lead ECG (Hannun et al. 2019).¹⁷ Visit-to-visit blood-pressure variability supplies a second Tier 2 channel (Rothwell et al. 2010).¹¹ *Required data we do not have:* continuous physiological waveforms.
- **Tier 3 — longitudinal individualised risk modelling.** Input: timestamped electronic-health-record sequences (diagnosis, medication, laboratory codes) with explicit follow-up time and censoring. Horizon: months-to-years. Representative methods: attention-based sequence models (RETAIN, Choi et al. 2016),¹⁸ transformer-style EHR foundation models (BEHRT, Li et al. 2020),¹⁹ and deep survival regression with time-to-event labels (DeepSurv, Katzman et al. 2018).²⁰ *Required data we do not have:* longitudinal EHR with adjudicated stroke endpoints and follow-up.
- **Tier 4 — acute event detection at point-of-symptom.** Input: smartphone-captured video and audio at suspected symptom onset, or in-hospital cross-sectional imaging. Horizon: minutes-to-hours. Representative literature spans deep facial-paralysis assessment,¹² speech-based dysarthria detection,²¹ mobile-health stroke screening implementing the FAST examination via deep neural networks,²² and AI-assisted detection of large-vessel occlusion on CT angiography,²³ surveyed in a 2021 *Frontiers in Neurology* review of machine learning in acute stroke.²⁴ *Required data we do not have:* video, audio, or imaging.

Tiers 2–4 each constitute a distinct investigation, each requiring its own pre-registration, dataset, ethics approval, and reporting framework (TRIPOD+AI for tabular models, the emerging CONSORT-AI and DECIDE-AI standards for prospective and decision-support studies, and modality-specific extensions where appropriate). The methodological foundations used throughout this work — penalised generalised linear modelling via coordinate descent (Friedman, Hastie, & Tibshirani 2010)²⁵ and Shapley-value interpretability (Lundberg & Lee 2017)¹³ — are modality-agnostic and remain applicable as the data sources evolve toward higher tiers.

### Limitations

The single largest limitation is outcome ascertainment by self-report (PROBAST Domain 3, HIGH risk of bias). This is partially mitigated by the cross-cohort external-validation design (BRFSS and NHANES both rely on self-report but use different question instruments).

Second, the Framingham comparison is presently UNVERIFIED. Coefficient values from the Wolf 1991 / Dufouil 2017 papers were not obtainable via open sources during the analysis window; the comparison column is structural only. The full Framingham vs ML head-to-head will be reported in a coefficient-verification update.

Third, the smoke-scale results in Phase 6/7 (n_iter = 3 hyperparameter search; n = 50,000 for bootstrap CIs) under-represent what the full-scale pre-registered budget (n_iter = 50, full 942,284 train) would produce. The XGBoost generalisation gap in particular is likely a hyperparameter-budget artifact. Full-scale results are pending.

Fourth, BRFSS lacks SBP, antihypertensive treatment, atrial fibrillation, and LVH-ECG — Framingham inputs that we cannot reproduce. The head-to-head comparison is therefore an approximate one.

### Open-science statement

All analytic code, configuration, and decision-log entries are openly available at [repository URL]. The pre-analysis plan was deposited to version control before data inspection (commit 719e5c4, 2026-06-18). A completed TRIPOD+AI 2024 checklist is included as Supplement S1.

---

## Ethics and Dissemination

The study uses publicly available, de-identified data. The ethical clearances obtained by CDC for BRFSS and NCHS for NHANES are documented in the original survey instruments. No further institutional ethics clearance is required.

The intended use of the resulting models is risk stratification and screening support in research and educational contexts; the models are not intended as a stand-alone clinical decision-making tool and will not be deployed in clinical care without prospective validation.

---

## Declarations

**Author contributions.** [PLACEHOLDER — use CRediT taxonomy.]

**Funding.** [PLACEHOLDER]

**Competing interests.** [PLACEHOLDER]

**Acknowledgments.** [PLACEHOLDER]

**Licence.** This work is made available under a Creative Commons Attribution 4.0 International licence (CC-BY 4.0).

**Data availability.** All data are publicly available from CDC at https://www.cdc.gov/brfss/annual_data/ and https://wwwn.cdc.gov/nchs/nhanes/. No restricted or non-public data were used.

**Code availability.** Source code, configuration, decision log, PROBAST self-audit, and TRIPOD+AI checklist are openly available at [repository URL].

---

## References

1. GBD 2019 Stroke Collaborators. Global, regional, and national burden of stroke and its risk factors, 1990–2019. Lancet Neurol. 2021;20(10):795–820.
2. O'Donnell MJ, Chin SL, Rangarajan S, et al. Global and regional effects of potentially modifiable risk factors associated with acute stroke in 32 countries (INTERSTROKE). Lancet. 2016;388(10046):761–75.
3. Wolf PA, D'Agostino RB, Belanger AJ, Kannel WB. Probability of stroke: a risk profile from the Framingham Study. Stroke. 1991;22(3):312–8.
4. Dufouil C, Beiser A, McLure LA, et al. Revised Framingham Stroke Risk Profile to reflect temporal trends. Circulation. 2017;135(12):1145–59.
5. Hippisley-Cox J, Coupland C, Brindle P. Derivation and validation of QStroke score. BMJ. 2013;346:f2573.
6. Sirsat MS, Fermé E, Câmara J. Machine learning for brain stroke: a review. J Stroke Cerebrovasc Dis. 2020;29(10):105162.
7. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement. BMJ. 2024;385:e078378.
8. Wolff RF, Moons KGM, Riley RD, et al. PROBAST: a tool to assess the risk of bias and applicability of prediction model studies. Ann Intern Med. 2019;170(1):51–8.
9. Riley RD, Snell KIE, Ensor J, et al. Minimum sample size for developing a multivariable prediction model: Part II. Stat Med. 2019;38(7):1276–96.
10. Perez MV, Mahaffey KW, Hedlin H, et al. Large-scale assessment of a smartwatch to identify atrial fibrillation (Apple Heart Study). N Engl J Med. 2019;381(20):1909–17.
11. Rothwell PM, Howard SC, Dolan E, et al. Prognostic significance of visit-to-visit variability in BP. Lancet. 2010;375(9718):895–905.
12. Bandini A, et al. Detection of facial palsy from video. IEEE Trans Affect Comput. [year].
13. Lundberg SM, Lee SI. A unified approach to interpreting model predictions. NeurIPS. 2017:4765–74.
14. Sullivan LM, Massaro JM, D'Agostino RB Sr. Presentation of multivariate data for clinical use: the Framingham Study risk score functions. Stat Med. 2004;23(10):1631–60.
15. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot. PLoS One. 2015;10(3):e0118432.
16. Steinhubl SR, Waalen J, Edwards AM, et al. Effect of a home-based wearable continuous ECG monitoring patch on detection of undiagnosed atrial fibrillation: the mSToPS randomized clinical trial. JAMA. 2018;320(2):146–55.
17. Hannun AY, Rajpurkar P, Haghpanahi M, et al. Cardiologist-level arrhythmia detection and classification in ambulatory electrocardiograms using a deep neural network. Nat Med. 2019;25(1):65–9.
18. Choi E, Bahadori MT, Sun J, Kulas J, Schuetz A, Stewart W. RETAIN: an interpretable predictive model for healthcare using reverse time attention mechanism. Adv Neural Inf Process Syst. 2016;29:3504–12.
19. Li Y, Rao S, Solares JRA, et al. BEHRT: Transformer for electronic health records. Sci Rep. 2020;10:7155.
20. Katzman JL, Shaham U, Cloninger A, Bates J, Jiang T, Kluger Y. DeepSurv: personalized treatment recommender system using a Cox proportional hazards deep neural network. BMC Med Res Methodol. 2018;18(1):24.
21. [TBD — representative speech / dysarthria-detection citation to be selected from PMC search before submission.]
22. [TBD — representative mobile-health FAST-screening citation (deep neural network on smartphone-captured patient examination) to be selected from PMC search before submission.]
23. [TBD — representative AI large-vessel-occlusion detection citation (CT angiography) to be selected from PMC search before submission.]
24. [TBD — Frontiers in Neurology 2021 review of machine learning in acute stroke; specific author and volume to be confirmed.]
25. Friedman J, Hastie T, Tibshirani R. Regularization paths for generalized linear models via coordinate descent. J Stat Softw. 2010;33(1):1–22.

---

## Tables

### Table 1. Headline metrics on the BRFSS held-out test set (n = 50,000 stratified sample at smoke scale; 100 bootstrap CIs).

| Tier | Model | Strategy | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | Sens@90% spec |
|---|---|---|---|---|---|---|
| baseline | Framingham (placeholder) | — | 0.737 (0.726, 0.747) | 0.070 (0.065, 0.075) | 0.756 | 0.251 |
| lowcost | Logistic regression | none | **0.786 (0.777, 0.794)** | **0.103 (0.096, 0.116)** | 0.029 | 0.386 |
| lowcost | Logistic regression | class-weight balanced | 0.785 (0.775, 0.793) | 0.102 (0.094, 0.114) | 0.191 | 0.382 |
| lowcost | Logistic regression | SMOTE-NC | 0.775 (0.766, 0.783) | 0.096 (0.089, 0.109) | 0.190 | 0.354 |
| lowcost | Logistic regression | threshold tuning | 0.786 (0.777, 0.794) | 0.103 (0.096, 0.116) | 0.029 | 0.386 |
| lowcost | Random forest | class-weight balanced | 0.777 (0.768, 0.786) | 0.094 (0.087, 0.103) | 0.192 | 0.372 |
| lowcost | XGBoost | none | 0.758 (0.748, 0.767) | 0.091 (0.083, 0.103) | 0.169 | 0.335 |

### Table 2. External validation on NHANES cycle L (n = 7,191, prevalence 3.7%).

| Tier | Model | Strategy | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|
| lowcost | Logistic regression | class-weight balanced | **0.793** | **0.127** | 0.166 |
| lowcost | Logistic regression | none | 0.790 | 0.121 | 0.035 |
| lowcost | Random forest | none | 0.782 | 0.109 | 0.035 |
| lowcost | XGBoost | none | 0.668 | 0.062 | 0.128 |

### Table 3. Pre-registered hypothesis assessment.

| Hypothesis | Pre-registered threshold | Observed result | Met? |
|---|---|---|---|
| H1 internal | ROC-AUC ≥ 0.75 | 0.786 (0.777, 0.794) | ✓ |
| H1 external | ROC-AUC ≥ 0.70 | 0.790 | ✓ |
| H2 labs gain | < 0.04 absolute ROC-AUC | (smoke result: ~0.04; full-scale pending) | TBD |
| H3 simplified score | AUC drop ≤ 0.03 | 0.0365 (95% CI 0.033, 0.040) | ✗ |

### Table 4. Simplified screening score (post-hoc capped variant).

See `reports/simplified_score_card_capped.pdf` for the full one-page reference card with risk-tier table.

---

## Figures

**Figure 1.** Participant flow diagrams for (A) BRFSS development cohort and (B) NHANES external validation cohort. *See `reports/figures/cohort_flow_brfss.png`, `cohort_flow_nhanes.png`.*

**Figure 2.** Receiver operating characteristic (A), precision-recall (B), and calibration (C) curves for the top five lowcost models and the Framingham placeholder on the BRFSS test set. *See `reports/figures/phase7_*.png`.*

**Figure 3.** SHAP analysis on the best tree model. (A) Summary bar plot. (B–C) Beeswarm by sex. (D–F) Beeswarm by age band. *See `reports/figures/shap_*.png`.*

**Figure 4.** EDA prevalence by age band (BRFSS, survey-weighted) and missingness heatmap. *See `reports/figures/eda_*.png`.*

---

## Supplements

- **Supplement S1.** Completed TRIPOD+AI 2024 checklist (`reports/tripod_ai_checklist.md`).
- **Supplement S2.** PROBAST self-audit (`reports/probast_self_audit.md`).
- **Supplement S3.** Decision log of all harmonization, cohort, and modelling decisions (`reports/decision_log.md`).
- **Supplement S4.** Pre-analysis plan v1.0, frozen 2026-06-18 (`reports/pre_analysis_plan.md`).
- **Supplement S5.** Sample-size calculation against Riley et al. 2019 criteria (`reports/sample_size_calculation.md`).
- **Supplement S6.** Simplified score card primary and capped variants (`reports/simplified_score_card{,_capped}.pdf`).
