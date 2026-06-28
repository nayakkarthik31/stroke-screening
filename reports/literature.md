# Literature Review — Phase 0

This document summarises the six prior works that anchor the design of this study. Each entry lists the citation, three to five takeaways, and how the work is used in our project. References to other supporting literature appear inline.

---

## 1. TRIPOD+AI 2024 — the reporting backbone

**Citation.** Collins GS, Moons KGM, Dhiman P, Riley RD, Beam AL, Van Calster B, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. doi:10.1136/bmj-2023-078378.

**Takeaways.**

- Supersedes the 2015 TRIPOD statement and is the current reporting standard for clinical prediction models, irrespective of whether regression or machine learning methods are used.
- 27 main items grouped into Title, Abstract, Introduction, Methods, Open Science, Patient and Public Involvement, Results, and Discussion. With sub-items, the full checklist totals 52 entries; each item is labelled D (development), E (evaluation), or both.
- Explicitly adds items that earlier prediction-model reporting standards lacked: class-imbalance handling (item 13), fairness (item 14), open-science/code-and-data sharing (items 18e and 18f), and patient and public involvement (item 19).
- Pairs with the separate TRIPOD+AI for Abstracts checklist for journal- and preprint-style abstract reporting.

**How we use it.** We treat TRIPOD+AI as a *living* checklist filled in phase by phase, not as a final-pass document. The compliance map is in `reports/tripod_ai_checklist.md`. Items 18c and 18d (protocol availability and registration) are the reason this entire `reports/` directory is version-controlled and committed before any data is touched.

---

## 2. PROBAST — independent risk-of-bias audit

**Citation.** Wolff RF, Moons KGM, Riley RD, Whiting PF, Westwood M, Collins GS, et al. PROBAST: a tool to assess the risk of bias and applicability of prediction model studies. *Ann Intern Med* 2019;170(1):51–58. doi:10.7326/M18-1376.

**Takeaways.**

- A structured tool with four domains — Participants, Predictors, Outcome, Analysis — and 20 signalling questions, each rated for risk of bias and for applicability to the review question.
- Designed primarily for systematic reviews of prediction models, but the signalling questions are equally useful as a *self*-audit during study design and analysis.
- The Analysis domain is the most-flagged source of bias in published ML prediction-model studies — usually around sample-size adequacy, handling of missing data, and inappropriate evaluation of performance.
- The companion explanation and elaboration paper (Moons et al., *Ann Intern Med* 2019;170:W1) walks each signalling question through worked examples.

**How we use it.** Before training, we will walk our own protocol through every PROBAST signalling question and document any "high risk" answers in `reports/probast_self_audit.md` (to be created at the end of Phase 4). PROBAST also disciplines the Limitations section of the eventual manuscript.

---

## 3. Sirsat et al. 2020 — state-of-the-art snapshot for ML in stroke

**Citation.** Sirsat MS, Fermé E, Câmara J. Machine learning for brain stroke: a review. *J Stroke Cerebrovasc Dis* 2020;29(10):105162. doi:10.1016/j.jstrokecerebrovasdis.2020.105162.

**Takeaways.**

- Organises the ML-for-stroke literature into four clinical tasks: prevention/risk prediction, diagnosis, treatment-effect estimation, and outcome/prognosis prediction. Our project sits squarely in the first task.
- Provides a citation backbone of prior work for the literature section of the eventual manuscript, particularly for non-imaging risk-prediction approaches.
- Documents recurring methodological weaknesses across the field: heavy reliance on small or non-representative datasets, limited external validation, inconsistent reporting, and limited interpretability.
- Surveys the algorithm families most commonly applied — logistic regression, decision trees and random forests, SVMs, gradient-boosted trees, and neural networks — which validates our planned three-estimator comparison.

**How we use it.** Sirsat et al. serves as our "what has already been tried" reference and as evidence for the methodological gaps we deliberately target (external validation across BRFSS→NHANES, explicit fairness/subgroup reporting, pre-registered analysis plan, open code and data).

---

## 4. Wolf et al. 1991 — Framingham Stroke Risk Profile (original)

**Citation.** Wolf PA, D'Agostino RB, Belanger AJ, Kannel WB. Probability of stroke: a risk profile from the Framingham Study. *Stroke* 1991;22(3):312–318. doi:10.1161/01.STR.22.3.312.

**Takeaways.**

- The original Framingham Stroke Risk Profile (FSRP). Provides sex-specific Cox regressions for ten-year incident stroke probability.
- Predictors: age, systolic blood pressure, use of antihypertensive therapy, current cigarette smoking, prior cardiovascular disease, atrial fibrillation, left ventricular hypertrophy on ECG, and diabetes mellitus.
- Distilled the model into a sex-specific integer point score plus a lookup table — an early example of the same "simplified score" pattern we plan to apply in Phase 8.
- For decades after publication this was the most-cited stroke risk score and is still the benchmark most clinicians have heard of.

**How we use it.** The 1991 FSRP is reimplemented as a *sensitivity* baseline (the Revised FSRP from Dufouil et al. 2017 is the *primary* baseline). The sex-specific point-table format is the template for our own simplified screening card in Phase 8.

---

## 5. Dufouil et al. 2017 — Revised Framingham Stroke Risk Profile

**Citation.** Dufouil C, Beiser A, McLure LA, Wolf PA, Tzourio C, Howard VJ, et al. Revised Framingham Stroke Risk Profile to reflect temporal trends. *Circulation* 2017;135(12):1145–1159. doi:10.1161/CIRCULATIONAHA.115.021275.

**Takeaways.**

- Recalibrates the FSRP using pooled Framingham original-cohort and offspring-cohort data, addressing the well-known over-estimation of contemporary stroke risk by the 1991 coefficients.
- Retains the same predictor set as the 1991 model, so the comparison with our low-cost model is variable-for-variable except that the RFSRP uses measured systolic blood pressure where our BRFSS predictors include only self-reported hypertension.
- External-validated against the REGARDS cohort, providing evidence that the recalibration generalises beyond Framingham.
- Includes worked-example probabilities for representative patient profiles, which are exactly the values we use to unit-test our reimplementation in Phase 4.

**How we use it.** The RFSRP is reimplemented as the primary clinical baseline (`models/baselines.py`). Every reported model AUC must sit next to an RFSRP column. Reclassification (NRI/IDI) in Phase 7 is computed against RFSRP, not against the 1991 FSRP.

---

## 6. Hippisley-Cox et al. 2013 — QStroke

**Citation.** Hippisley-Cox J, Coupland C, Brindle P. Derivation and validation of QStroke score for predicting risk of ischaemic stroke in primary care and comparison with other risk scores: a prospective open cohort study. *BMJ* 2013;346:f2573. doi:10.1136/bmj.f2573.

**Takeaways.**

- Sex-specific Cox proportional-hazards models derived on the UK QResearch primary-care database (millions of patients), externally validated on a held-out QResearch subset and on THIN.
- Predictor set is broader than FSRP/RFSRP and includes social-determinant variables (Townsend deprivation index, ethnicity) plus clinical comorbidities (atrial fibrillation, rheumatoid arthritis, chronic kidney disease, valvular heart disease, family history of premature CHD) that are not in the Framingham equations.
- Reports C-statistics around 0.77 for women and 0.75 for men in derivation, which sets a realistic discrimination ceiling for predictor sets of similar richness.
- Free open-source online calculator (qstroke.org) is publicly available, which is itself a template for the simplified-score deliverable we plan to release.

**How we use it.** QStroke is our secondary clinical benchmark and the model whose predictor list we look to for variables we may have missed (notably deprivation indices and atrial fibrillation). Because BRFSS does not consistently capture atrial fibrillation, we will explicitly comment on the missing-variable gap relative to QStroke in the limitations section.

---

## Supplementary references cited in the protocol

- **STARD 2015** — Bossuyt PM, et al. STARD 2015: an updated list of essential items for reporting diagnostic accuracy studies. *BMJ* 2015;351:h5527. Used for reporting the simplified screening score as a diagnostic instrument.
- **Riley sample-size criteria** — Riley RD, et al. Minimum sample size for developing a multivariable prediction model: Part II — binary and time-to-event outcomes. *Stat Med* 2019;38(7):1276–1296. Used to defend predictor count vs. effective sample size.
- **PR-AUC under imbalance** — Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS One* 2015;10(3):e0118432. Justifies our choice of average precision as the model-selection metric.
- **SHAP** — Lundberg SM, Lee SI. A unified approach to interpreting model predictions. *NeurIPS* 2017. And: Lundberg SM, et al. From local explanations to global understanding with explainable AI for trees. *Nat Mach Intell* 2020;2:56–67.
- **Sullivan rounding** — Sullivan LM, Massaro JM, D'Agostino RB Sr. Presentation of multivariate data for clinical use: the Framingham Study risk score functions. *Stat Med* 2004;23(10):1631–1660. The method we apply to derive the integer-point simplified score.

---

## Broader scan — other stroke and CVD risk scores worth citing

The six anchor works above are the *load-bearing* references. The results manuscript will additionally need to acknowledge other risk scores in the Introduction so it does not overclaim novelty:

- **Cardiovascular Health Study (CHS) Stroke Risk Score** — Lumley T, et al. A stroke prediction score in the elderly: validation and Web-based application. *J Clin Epidemiol* 2002;55(2):129–136. Derived in adults ≥ 65; useful comparator for the older-adult subgroup.
- **Stroke Risk in Atrial Fibrillation Working Group** — Comparison of 12 risk stratification schemes to predict stroke in patients with non-valvular atrial fibrillation. *Stroke* 2008;39(6):1901–1910. Relevant context for why we don't model AF-specific risk in the headline analysis.
- **CHA₂DS₂-VASc** — Lip GYH, et al. Refining clinical risk stratification for predicting stroke and thromboembolism in atrial fibrillation. *Chest* 2010;137(2):263–272. The standard AF-stroke score; cited to demarcate scope (we are not AF-specific).
- **ABCD² score** — Johnston SC, et al. Validation and refinement of scores to predict very early stroke risk after transient ischaemic attack. *Lancet* 2007;369(9558):283–292. TIA-specific; cited to demarcate scope (we are not TIA-specific).
- **ASCVD Pooled Cohort Equations** — Goff DC Jr, et al. 2013 ACC/AHA guideline on the assessment of cardiovascular risk. *Circulation* 2014;129(25 suppl 2):S49–S73. The current U.S. clinical-guideline default for atherosclerotic CVD (which includes stroke as a component outcome). Often the score a clinician would actually pull up; cited for clinical-decision context.

## Documented search strategy

A proper systematic search of prior ML-on-stroke-prediction work was **not** executed at Phase 0; the literature.md above reflects a curated prior-knowledge scan. The results paper will reference a documented search executed before manuscript drafting (Phase 9). The pre-specified search strategy is:

- **Databases.** PubMed; Embase; Web of Science.
- **Date range.** 2015-01-01 to manuscript-drafting date.
- **Search terms (PubMed syntax).** `("stroke"[MeSH] OR "cerebrovascular accident") AND ("machine learning" OR "artificial intelligence" OR "deep learning" OR "random forest" OR "gradient boosting" OR "XGBoost" OR "neural network") AND ("BRFSS" OR "NHANES" OR "Behavioral Risk Factor Surveillance" OR "National Health and Nutrition Examination" OR "public health dataset" OR "screening")`
- **Inclusion.** Original research developing or validating a stroke risk prediction model using publicly available U.S. survey data, published in English, peer-reviewed.
- **Exclusion.** Imaging-only models; in-hospital outcome / mortality / disability models; case reports; commentaries.
- **Screening.** Title + abstract by lead author; full-text by lead + supervisor; PRISMA-style flow diagram in the results manuscript supplement.

The literature.md will be updated with the screened result set when the search is executed.

## U.S. stroke health inequalities — for TRIPOD+AI item 3c

The Introduction of the results paper will include the following inequalities content, with citations:

- **Race/ethnicity gap.** Age-adjusted stroke mortality is approximately 50% higher in non-Hispanic Black adults than in non-Hispanic White adults in the U.S.; cite the most recent CDC mortality statistics and the American Heart Association annual statistical update.
- **Geographic gap.** The "Stroke Belt" of the southeastern U.S. has stroke mortality rates roughly 30–40% above the national average; cite Howard G, et al. *Stroke* 2013 and the REGARDS cohort findings.
- **Socioeconomic gap.** Lower educational attainment and lower income are independently associated with elevated stroke risk in the REGARDS cohort and in other U.S. population studies.
- **Implications for this study.** Our subgroup-AUC reporting by race and the socioeconomic predictors (education, income) in the low-cost tier are pre-specified responses to these inequalities. Whether the model performs equitably across subgroups is a primary fairness question of the project, not an after-the-fact check.

The full inequalities paragraph with citations will be drafted in Phase 9; this section commits us to including it.

## Gap statement (what this project adds)

Read together, the prior work establishes that (a) several well-calibrated clinical risk scores already exist (FSRP, RFSRP, QStroke), (b) machine learning has been widely applied to stroke prediction but with persistent reporting and external-validation weaknesses (Sirsat et al.; TRIPOD+AI motivation; PROBAST findings), and (c) the existing clinical scores require some inputs that are not routinely available in low-resource primary care.

This project addresses three concrete gaps:

1. **Low-cost predictor set.** A pre-specified comparison of model performance using only routinely collected, non-laboratory predictors versus a lab-augmented tier — a comparison rarely reported head-to-head in the literature.
2. **Open external validation.** BRFSS-trained models scored on NHANES, with all code and configuration openly available, in contrast to the imaging-cohort or single-institution datasets that dominate prior ML-for-stroke work.
3. **A distilled, deployable artifact.** A Sullivan-rounded integer-point screening card released alongside the manuscript, designed for community-health-worker use, with a pre-registered acceptance bar (≤ 0.03 ROC-AUC loss versus the full logistic model).
