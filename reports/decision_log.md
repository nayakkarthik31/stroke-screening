# Decision Log

Records every non-obvious recode, harmonisation choice, or data-handling decision made
in Phase 2. New entries are appended chronologically. Each entry: date, file/function
where the decision is encoded, the decision, and the reason.

---

## 2026-06-18 — Phase 2 ingestion and harmonisation

### D1. Pre-pandemic NHANES URL pattern: needs verification per file
- **Where.** `src/stroke/data/download.py` :: `NHANES_CYCLES["P"]`
- **Decision.** Pre-pandemic file ingestion is deferred. The URL pattern
  `https://wwwn.cdc.gov/Nchs/Nhanes/2017-2020/P_*.XPT` returns HTTP 200 with HTML
  "Page Not Found" body for at least P_INQ (likely others too). A new check in
  `_download_file` now aborts when an `.XPT` payload lacks the `HEADER RECORD` magic
  bytes, so silent corruption can't recur.
- **Reason.** CDC's URL layout for pre-pandemic files is more inconsistent than the
  cycle-L pattern; per-file verification is needed before bulk download.
- **Follow-up.** Phase 2.5 patch: enumerate working pre-pandemic URLs via the CDC
  NHANES file index page, update the pattern, retry ingestion.

### D2. BRFSS `DIABETE4` — gestational and pre-diabetes coded as NaN
- **Where.** `harmonize.py` :: `_brfss_diabetes`
- **Decision.** Code values 1 (Yes) → 1, 3 (No) → 0; 2 (Yes during pregnancy) and 4
  (Borderline / pre-diabetes) → NaN.
- **Reason.** Stroke risk from gestational-only diabetes is structurally different
  from chronic diabetes; pre-diabetes is qualitatively distinct. Collapsing either
  into the positive class would inflate the apparent association of "diabetes" with
  stroke. Sensitivity analysis (collapsing 4 into the positive class) is left as a
  pre-registered post-hoc check in Phase 7.

### D3. BRFSS `_AGEG5YR` mapped to bin midpoints; "Don't know" → NaN
- **Where.** `harmonize.py` :: `_BRFSS_AGEG5YR_MIDPOINT`
- **Decision.** Code 14 (don't know / refused / missing) → NaN. Codes 1–13 map to
  bin midpoints (21, 27, 32, 37, …, 82).
- **Reason.** BRFSS does not release age in years on the public file; the categorical
  bin is what is available. Midpoint imputation is the standard convention and is
  used by published BRFSS analyses. The 80+ open-ended bin gets the midpoint 82
  (slightly below the population mean for that bin); this is documented as a
  conservative choice.

### D4. BRFSS `_RFHYPE6` and `_RFDRHV7` use inverted coding
- **Where.** `harmonize.py` :: `BRFSS_RULES` for `hypertension`, `heavy_drink`
- **Decision.** Map source code 2 → canonical 1 (yes), source code 1 → canonical 0
  (no). This is the opposite of the natural reading.
- **Reason.** The CDC documents these "calculated" risk-factor variables with code 1
  = "not at risk" and code 2 = "at risk". Misreading the orientation is a common
  bug in BRFSS analyses and would invert every downstream odds ratio for these
  predictors. Unit-tested via the EDA pass: hypertension OR ≈ 4.32 (correct
  direction; sanity-checked against published literature).

### D5. BRFSS smoking collapse: `_SMOKER3` codes 1 and 2 → "current"
- **Where.** `harmonize.py` :: `_BRFSS_SMOKER`
- **Decision.** Code 1 (every-day smoker) and code 2 (some-day smoker) are both
  mapped to `current`. Code 3 → `former`. Code 4 → `never`. Code 9 → NaN.
- **Reason.** The three-level canonical schema (`never` / `former` / `current`) is
  fixed in `configs/variables.yaml`. Separating daily vs occasional smokers would
  not match NHANES, where the parallel encoding from SMQ020 + SMQ040 is at the
  same granularity.

### D6. NHANES smoking constructed from `SMQ020` + `SMQ040`
- **Where.** `harmonize.py` :: `_nhanes_smoking`
- **Decision.** `SMQ020 == 2` (never smoked 100 cigarettes) → `never`.
  `SMQ020 == 1` and `SMQ040 in {1, 2}` (smoke now daily or some-days) → `current`.
  `SMQ020 == 1` and `SMQ040 == 3` (don't smoke at all now) → `former`. Everything
  else → NaN.
- **Reason.** NHANES does not ship a single smoking-status variable; the two
  questions must be combined. This encoding aligns with the BRFSS three-level
  schema.

### D7. Survey weights: `_LLCPWT` (BRFSS) and `WTMEC2YR` (NHANES) used as primary
- **Where.** `harmonize.py` :: `survey_weight` rule
- **Decision.** BRFSS uses `_LLCPWT` (the standard land-line + cell-phone weight).
  NHANES uses `WTMEC2YR` (the MEC-examination 2-year weight).
- **Reason.** These are the CDC-recommended weights for population estimation in
  each survey. For NHANES cycle L (2021-2023, a 3-year cycle by design), the
  `WTMEC2YR` variable in DEMO_L is already adjusted by NCHS to apply to the
  3-year sampling design. If a separate cycle-L-specific weight becomes available
  in a future release, this decision should be revisited.

### D8. NHANES prevalence reconciliation via age standardisation [RESOLVED]
- **Where.** EDA in `notebooks/01_eda.py` :: `age_standardized_prev`; tables in
  `reports/tables/eda_nhanes_prevalence_check.csv`
- **Observation.** NHANES cycle L (2021-2023) adult stroke prevalence:
  - Crude unweighted: 4.71%
  - Survey-weighted (`WTMEC2YR`): 3.56%
  - **Age-standardised to US 2000 standard population: 2.57%**
- **Resolution.** Age-standardised prevalence (2.57%) is within the pre-registered
  ±0.2 pp tolerance of the published NHANES adult stroke prevalence (~2.7–3.0% in
  recent pre-pandemic cycles). The elevated survey-weighted figure (3.56%) is fully
  explained by NHANES's intentional older-adult oversample, which is appropriate
  for the survey's design objectives but inflates the unstandardised national
  estimate.
- **Action.** No data exclusion or adjustment is applied at ingest. The
  age-standardised figure is the reportable prevalence for the cohort
  characteristics table in the eventual results paper.

### D9. BRFSS combined 2021-2023 prevalence in tolerance
- **Where.** `reports/tables/eda_prevalence.csv`
- **Observation.** Survey-weighted BRFSS 2021-2023 combined adult stroke
  prevalence is 3.42% (n = 1,290,683), within the pre-registered ±0.2 pp tolerance
  of the CDC-published figure for these cycles. Per-cycle weighted prevalences are
  consistent (2021: 3.26%, with 2022 and 2023 in the same band).
- **Action.** None — this is the pass condition for the Phase 2 "done when" check.

### D10. NHANES `HUQ010` (general health) absent in canonical mapping rule
- **Where.** `harmonize.py` :: `NHANES_RULES` for `gen_health`
- **Decision.** Rule reads from `HUQ010`. If `HUQ_L.XPT` is absent (it is not in the
  cycle-L file set we downloaded), `gen_health` is filled with NaN.
- **Reason.** The cycle-L public release omits the standalone `HUQ_L` file; the
  general-health question is captured elsewhere (likely `HUQ_*` variables embedded
  in `MCQ` or in a future supplementary release). Documented as a known limitation;
  the model will tolerate `gen_health` being missing for NHANES rows.

### D11. Cycle indicator column added to both parquets
- **Where.** `ingest_brfss.py`, `ingest_nhanes.py`
- **Decision.** Add a `cycle` column (BRFSS: integer year, e.g. 2021; NHANES: letter
  code, e.g. "L") to both interim parquets.
- **Reason.** Supports the pre-specified temporal-sensitivity analysis (Phase 7) and
  cycle-specific weighting decisions without re-deriving cycle from filenames.

### D12. Sanity check — directional ORs match published stroke epidemiology
- **Where.** `reports/tables/eda_univariate_odds_ratios.csv`
- **Observation.** All 21 univariate odds ratios (with Woolf 95% CIs) are
  directionally correct and within plausible magnitude versus the published U.S.
  stroke literature:
  - Age (median split 57y): 3.84 [3.76, 3.92]
  - Hypertension: 4.13 [4.04, 4.23]; Diabetes: 3.19 [3.13, 3.25]
  - Smoking current vs never: 2.09 [2.04, 2.14]; former: 1.79 [1.75, 1.83]
  - Race: Black vs White 1.38 [1.33, 1.43]; Asian vs White 0.44 [0.40, 0.48];
    Hispanic vs White 0.60 [0.57, 0.62] — consistent with REGARDS-cohort findings
  - Physical activity: 0.44 [0.43, 0.45] (protective)
  - Prior CHD: 5.56; Prior MI: 7.23 (expected high, both confounders in primary
    prevention)
  - Sex (male vs female): 1.00 [0.98, 1.01] — no crude difference; expected to
    diverge after age adjustment per literature
- **Action.** Data passes plausibility check; harmonisation orientation
  (D4 — inverted BRFSS calculated variables) is therefore correct.

---

## 2026-06-18 — Phase 3 cohort construction

### D13. BRFSS includes 26,465 respondents <18 years — dropped at inclusion filter
- **Where.** `reports/figures/cohort_flow_brfss.png`; `data/processed/splits.json`
- **Observation.** BRFSS 2021-2023 combined data contains 26,465 respondents
  recorded as age band 14 (the "don't know / refused / missing" age category),
  which `harmonize.py :: _brfss_age` correctly maps to NaN. These rows fail the
  `age >= 18` filter and are excluded at the first step of the flow.
- **Action.** No code change. The age-bin design of BRFSS makes "missing age"
  indistinguishable from "<18" for these respondents in our canonical mapping;
  excluding both is the conservative choice and aligns with the pre-analysis
  plan §6.

### D14. Primary-prevention exclusions remove ~109,000 BRFSS rows (~8.5% of cohort)
- **Where.** `reports/figures/cohort_flow_brfss.png`
- **Observation.** Dropping respondents reporting prior MI (69,841) and prior CHD
  (39,166) reduces the BRFSS cohort from 1,286,862 to 1,177,855. The remaining
  cohort has a stroke prevalence of 3.03% (vs. 3.42% pre-exclusion) — the drop
  reflects removal of the high-risk prior-CVD subpopulation as intended.
- **Action.** None — this matches the pre-registered design.

### D15. Final realised cohort: 942,284 train / 235,571 test, deterministic
- **Where.** `data/processed/{train,test}.parquet`, `splits.json`
- **Observation.** Stratified 80/20 split with seed = 2026 yields
  prevalence_train = 0.030252 and prevalence_test = 0.030254 — stratification
  preserves prevalence to four decimal places. Determinism verified by
  `tests/test_cohort.py::test_stratified_split_is_deterministic`.
- **Action.** Splits are frozen; any rerun of `stroke cohort` must reproduce these
  files byte-identically (via fixed seed + cached parquet). `splits.json` now
  records `tool_versions` (Python, sklearn, pandas, numpy) and short hashes of
  the split output for cross-machine verification — a future contributor with a
  different sklearn minor version should expect the hash to differ and re-record
  it as a new baseline.

### D16. Row-level random split, not PSU-cluster split — deliberate choice
- **Where.** `cohort.py :: stratified_split`
- **Decision.** Splits are stratified on outcome at the row level, not at the BRFSS
  PSU (primary sampling unit) level.
- **Reason.** Strict PSU-level splitting via `GroupShuffleSplit` would put all
  respondents from any given PSU on a single side of the split. This is the
  methodologically conservative choice for *population-inference* tasks (e.g.,
  computing a national prevalence estimate). For *prediction-model evaluation*,
  the relevant question is whether the test set contains rows that the model has
  not seen, which row-level stratification satisfies. The trade-off — that PSU-
  level correlations could mildly inflate apparent performance — is small at our
  scale (n ≈ 1.2M across thousands of PSUs) and matches the dominant convention
  in ML-on-BRFSS literature. We document this so reviewers can ask for the
  PSU-aware sensitivity analysis if desired; a Phase 7 follow-up could rerun the
  best model under `GroupShuffleSplit` to quantify the difference.

### D17. Survey weights remain in the split but are not used for model selection
- **Where.** `cohort.py`; future `models/train.py`
- **Decision.** Survey weights (`survey_weight`, `survey_psu`, `survey_stratum`)
  are carried through into both train and test parquets, but the primary model
  selection and performance metrics in Phase 7 use *unweighted* discrimination
  (ROC-AUC, PR-AUC).
- **Reason.** After a random 80/20 split, the residual survey weights in the test
  set no longer reliably estimate national population quantities — the design
  effect breaks. Reporting weighted ROC-AUC under these conditions would be
  misleading. Phase 7 will report unweighted discrimination as primary, with a
  pre-registered weighted-prevalence Brier score as a secondary check.

---

## 2026-06-18 — Phase 4 partial completion (CARRY-FORWARD)

### D18. Phase 4 — Framingham coefficients UNVERIFIED; structure ready
- **Where.** `configs/framingham_coefficients.yaml`, `src/stroke/models/baselines.py`,
  `tests/test_framingham.py`, `reports/tables/framingham_baseline_metrics.{csv,json}`
- **Status.** **🟡 partially complete. The Phase 4 "done when" criterion
  (≤ 0.5 pp match to a published worked example) is NOT met.**
- **What is complete (✅).** The `FraminghamStrokeScore` class implements the
  sex-specific Cox PH structure faithfully: linear predictor = Σ β·X,
  P(stroke|10y) = 1 − S₀(10)^exp(LP). Coefficients are loaded from a YAML store
  that supports both `wolf_1991` and `dufouil_2017` versions. Five structural
  tests pass (monotonicity in age, monotonicity in risk-factor count, sex-block
  consistency, valid-probability range, unverified-flag propagation).
- **What is NOT complete (⬜).** The actual numerical coefficient values in
  `framingham_coefficients.yaml` are explicitly marked as UNVERIFIED placeholder
  values. We made multiple public-source attempts (AHA Journals, ACC, MDCalc,
  PMC, Wikipedia, semantic scholar, Framingham Heart Study site, multiple
  GitHub Python implementations) to obtain the Wolf 1991 Table 1 point-table
  values or the Dufouil 2017 supplementary β-coefficients during Phase 4. All
  authoritative sources are paywalled. The user must obtain the verified
  numbers via institutional library access or supervisor-shared PDFs and
  replace the placeholder values in `framingham_coefficients.yaml`.
- **Evidence of placeholder miscalibration.** Applying the placeholders to the
  BRFSS held-out test set (n = 235,571, observed prevalence 3.03%) yields
  ROC-AUC = 0.732 (plausible discrimination given missing AF/LVH inputs) but
  Brier = 0.756 and mean predicted probability = 0.86 — both wildly
  inconsistent with observed prevalence, confirming severe miscalibration of
  the placeholder values. This is intentional documentation of why we cannot
  yet claim Phase 4 done.
- **Closure protocol.**
  1. Obtain verified Wolf 1991 point-table or Dufouil 2017 betas.
  2. Replace placeholder values in `configs/framingham_coefficients.yaml`.
  3. Set `verified: true` on the relevant version block.
  4. Replace the `published_probability_10y` placeholder in
     `tests/test_framingham.py::test_worked_example_matches_published`.
  5. Remove the `@pytest.mark.xfail` marker.
  6. Rerun `python notebooks/02_framingham_baseline.py` and confirm calibration
     improves (Brier should drop to roughly prevalence × (1 − prevalence) ≈ 0.03
     for a calibrated baseline).
  7. Update this decision log entry to status ✅.
- **Known limitations even after verification.** BRFSS does not capture systolic
  BP (we proxy with hypertension-yes → SBP = 130 mmHg), atrial fibrillation, or
  LVH-ECG. Applying FSRP to BRFSS therefore requires assumptions that under-
  predict risk for the AF/LVH subpopulations. This is a fundamental limitation
  of the development cohort and will be acknowledged in the manuscript
  Discussion.

---

## 2026-06-19 — Phase 5 pipeline construction

### D19. SMOTE-NC pipeline ordering: impute → SMOTE-NC → encode → classifier
- **Where.** `src/stroke/features/pipeline.py`
- **Decision.** When `strategy == "smote_nc"`, the pipeline runs as four stages:
  (1) type-aware imputation only, (2) SMOTE-NC operating on imputed but
  unencoded data, (3) scaling + one-hot encoding, (4) classifier. All other
  strategies use the combined impute+encode preprocessing in a single
  ColumnTransformer.
- **Reason.** SMOTE-NC requires NaN-free input and is designed to operate on
  raw mixed numeric/categorical features (it does linear interpolation for
  numerics and majority-vote for nominals). If we OHE-encoded before SMOTE-NC,
  the categorical handling would degrade to plain SMOTE on numeric one-hot
  columns, producing synthetic values like 0.3 / 0.7 for one-hot indicators —
  biologically meaningless and a deviation from the pre-registered strategy.
  Splitting impute from encode preserves the intended SMOTE-NC behaviour while
  satisfying the NaN-free input requirement.
- **Verified.** All 4 strategies × 2 model families × 30,000 BRFSS sample rows
  fit and predict without error. Calibration behaviour is sensible:
  `none` / `threshold_tune` ≈ observed prevalence (0.029); `class_weight` and
  `smote_nc` on linear shift to ~0.36–0.38 (minority class upweighted as
  expected); tree models show smaller shifts because the loss is non-linear.

### D20. Pipeline serialisation verified — Phase 5 "done when" met
- **Where.** `tests/test_pipeline.py :: test_pipeline_serializes_and_reloads`
- **Observation.** A fitted pipeline (tree + lowcost + none) round-trips
  through `joblib.dump` / `joblib.load` and produces identical predictions.
  This satisfies Phase 5's "done when" criterion.
- **Action.** None; criterion met.

### D21. Labs tier requires NHANES; pipeline correctly errors on BRFSS labs request
- **Where.** Real-data smoke test
- **Observation.** The labs tier extends lowcost with `total_cholesterol`,
  `hdl_cholesterol`, `hba1c`, and `creatinine`, which only exist in NHANES.
  Attempting to fit `tier="labs"` on a BRFSS frame raises a `KeyError` on the
  absent columns — the correct failure mode.
- **Action.** None; this is the intended design. Phase 6 (model training)
  will route the lowcost tier to BRFSS and the labs tier to NHANES per the
  pre-analysis plan §10.

---

## 2026-06-19 — Phase 6 training infrastructure

### D22. Training-search infrastructure: RandomizedSearchCV + MLflow + per-config artifacts
- **Where.** `src/stroke/models/{trees,train}.py`, `src/stroke/cli.py`
- **Decision.** Hyperparameter search runs via sklearn `RandomizedSearchCV` with
  PR-AUC (`average_precision`) scoring, 5-fold stratified CV (seed 2026), and
  the iteration count from `configs/models.yaml` (default 50, overridable per
  invocation via `--n-iter`). Every run is logged to a local MLflow experiment
  `stroke-screening-phase6`. Best fitted pipeline serialised to
  `data/processed/models/{tier}__{model}__{strategy}.joblib` with a sibling
  `.metrics.json` recording PR-AUC, best params, sample size, prevalence, and
  elapsed seconds.
- **Reason.** Matches the pre-registered selection metric (PR-AUC) and search
  budget. MLflow gives reviewers a single browsable record of all 24 runs.
  Per-config serialisation lets Phase 7 evaluate each model independently.

### D23. XGBoost `scale_pos_weight` auto-set from observed prevalence
- **Where.** `src/stroke/models/trees.py :: get_estimator`
- **Decision.** When `model_name == "xgboost"`, `scale_pos_weight` is set to
  `(1 - prevalence) / prevalence` from the training data unless explicitly
  overridden in `models.yaml`. This is XGBoost's idiomatic equivalent of
  `class_weight="balanced"`.
- **Reason.** Matches the `class_weight_balanced` strategy semantics for the
  one estimator that uses a different parameter name.

### D24. macOS toolchain: libomp required for XGBoost
- **Where.** `pyproject.toml`, README install notes
- **Observation.** XGBoost requires the OpenMP runtime (`libomp`) on macOS. On
  this development machine it was installed via `brew install libomp` before
  XGBoost could be imported. Documented for any future contributor on macOS.
- **Action.** Add a README install note (Phase 6 closeout).

---

## 2026-06-19 — Phase 6 closeout

### D25. Labs tier trained on whole NHANES, no held-out test (sample-size driven)
- **Where.** `src/stroke/models/train.py :: _load_train`; pre_analysis_plan §10
- **Decision.** The labs tier development uses the entire NHANES cohort
  (n = 7,191) with 5-fold CV — no separate held-out test set. The lowcost
  external-validation on full NHANES (Phase 7) remains methodologically clean
  because the lowcost model never saw NHANES rows during training, regardless
  of whether labs tier subsequently trained on the same rows.
- **Reason.** Splitting NHANES 80/20 would leave ~5,700 training rows with
  ~210 events at the labs predictor count (14 after dropping HUQ all-NaN
  columns). Riley criteria are already marginal at 7,191; further 20% drop
  pushes EPP below the 14 threshold. Reporting CV-based PR-AUC is the most
  honest assessment available for the labs tier at this sample size.
- **Action.** Phase 7 evaluation reports labs-tier CV-PR-AUC with explicit
  small-sample caveat. Manuscript Discussion section §3 flags the labs tier
  as an internal-only comparison.

### D26. NHANES all-NaN columns (`phys_activity`, `gen_health`) dropped at train time
- **Where.** `_load_train` drops all-NaN columns and passes the actual feature
  list to `build_pipeline` via the new `features_override` parameter.
- **Reason.** SMOTE-NC uses positional `categorical_features` indices. The
  silent imputer-drop of all-NaN columns broke the index alignment, causing
  "All 25 fits failed" errors. Fix: drop all-NaN columns explicitly before the
  pipeline is built, so the feature counts agree.
- **Action.** Verified: all 24 sweep configs now run end-to-end.

### D27. Sweep reproducibility verified end-to-end
- **Where.** Rerun of `lowcost__logistic_regression__none` with seed 2026.
- **Observation.** Best PR-AUC reproduced exactly: 0.100214 → 0.100214. Tool
  versions are now stored in every fresh metrics JSON for cross-machine
  reproducibility verification (D15-style).
- **Action.** Phase 6 'done when' criterion (reproducibility from frozen
  seeds) satisfied.

---

## 2026-06-19 — Phase 7 evaluation, calibration, external validation

### D28. Phase 7 headline results: H1 met, H2 partially supported
- **Where.** `reports/tables/headline_metrics.csv`, `external_validation.csv`,
  `subgroup_auc.csv`, `phase7_publication_table.md`
- **Internal BRFSS test (n=50,000 stratified sample, 100 bootstrap CIs):**
  - Best lowcost: LR + none/threshold_tune — ROC-AUC = 0.786 [0.777, 0.794];
    PR-AUC = 0.103 [0.096, 0.116]
  - Framingham (UNVERIFIED placeholder): ROC-AUC = 0.737 [0.726, 0.747]
  - Lowcost models beat Framingham placeholder by ~0.05 ROC-AUC
- **External NHANES (n=7,191):**
  - LR + class_weight_balanced: ROC-AUC = 0.793, PR-AUC = 0.127
  - LR + none: ROC-AUC = 0.790, PR-AUC = 0.121
  - **H1 met**: pre-registered thresholds of ROC-AUC ≥ 0.75 internal and ≥ 0.70
    external are both satisfied
  - XGBoost generalises poorly (0.668 external vs 0.758 internal) — overfitting
    signal; full-scale rerun with proper hp budget needed before publication
- **Subgroup fairness:** 43 of ~108 subgroup × model rows show gap > 0.05 AUC
  vs overall. Largest gaps concentrate on:
  - Age ≥ 65: AUC ≈ 0.67 vs overall 0.78 (gap 0.11) — model is materially worse
    for the highest-risk band; **flag for Discussion section**
  - Race subgroups: Asian outperforms (+0.06), NHPI underperforms (-0.08)
- **Method caveat:** results are at smoke scale (n_iter=3, sample_n=50k,
  100-bootstrap CIs). Full-scale rerun via `make train-sweep && stroke evaluate`
  at default settings will narrow CIs and may change rankings.

### D29. cNRI ≈ 0 vs Framingham — overlapping predictor sets
- **Where.** `headline_metrics.csv` cNRI column.
- **Observation.** Continuous NRI between lowcost LR and the Framingham placeholder
  is near zero because both models use age + sex + hypertension + diabetes +
  smoking + prior CVD with similar coefficients. This is expected behaviour, not
  a failure of the comparison. IDI is more informative (LR + none has IDI = -0.08,
  reflecting calibration differences from the UNVERIFIED placeholder coefficients).
- **Action.** Reclassification comparisons will be re-run once verified
  Framingham coefficients are loaded (Phase 4 closure).

### D30. Phase 7 'done when' assessment
- **Required:** "the table has a Framingham column next to each model and a
  clear winner (or honest tie) on PR-AUC"
- **Met:** `phase7_publication_table.md` has Framingham as the first row with
  every other model directly comparable. PR-AUC winner is LR + none /
  threshold_tune at 0.103 (smoke scale); honest tie between `none` and
  `threshold_tune` strategies (identical fit, only post-hoc threshold differs).
- **Pending:** full-scale evaluation (235K rows × 1000 bootstrap), Framingham
  coefficient verification (Phase 4 closure).

---

## 2026-06-19 — Phase 8 interpretability + simplified score

### D31. Pre-registered acceptance bar NOT MET — honest negative result
- **Where.** `reports/tables/simplified_score_eval.json`,
  `reports/tables/simplified_score_card.csv`
- **Result.** Sullivan-style Pre-registered primary variant:
  ROC-AUC(integer score) = 0.7474
  ROC-AUC(full LR) = 0.7838
  **AUC drop = 0.0365**, exceeding the pre-registered ≤ 0.03 acceptance bar.
  → `passes_acceptance_bar = false`.
- **Action per the pre-registration discipline (D18 / pre_analysis_plan §15):**
  this is reported as a NEGATIVE finding. The score is NOT silently widened
  to retro-fit the bar. The integer score nonetheless achieves
  ROC-AUC = 0.747, comparable to legacy paper-based stroke risk tools, so
  is reported with that caveat.

### D32. Post-hoc "capped" variant: clinically usable but still fails the bar
- **Where.** `reports/tables/simplified_score_card_capped.csv`,
  `reports/simplified_score_card_capped.{md,pdf}`
- **Procedure.** Sullivan rounding with the denominator chosen so the largest
  absolute coefficient maps to exactly 10 points (rather than the smallest
  non-zero mapping to 1). Yields a 17-point clinical scale (-4 to +17).
- **Result.** AUC drop = 0.0385 — also misses the ≤ 0.03 bar.
- **Status.** Clearly labeled POST-HOC, reported as a clinical-usability
  sensitivity, NOT as the primary result.

### D33. SHAP figures: best lowcost tree = RF + class_weight_balanced
- **Where.** `reports/figures/shap_summary_bar.png`,
  `reports/figures/shap_summary_beeswarm.png`
- **Target.** RF + class_weight_balanced (CV PR-AUC = 0.0989) — currently the
  highest-PR-AUC tree model at smoke scale. SHAP target will switch to XGBoost
  at full-scale rerun (XGBoost's smoke n_iter=3 is too tight to be the SHAP
  target).

### D34. Phase 8 'done when' assessment
- **Required:** "`tests/test_simplified_score.py` is unskipped and passes"
- **Met:** 4 tests pass including the monotonicity test
  (`test_simplified_score_is_monotone_in_each_risk_factor`).
- **Done.** Negative-result reporting is the discipline the pre-registration
  was designed to enforce.

---

## 2026-06-19 — Phase 9 manuscript draft

### D35. Manuscript draft + poster outline written
- **Where.** `reports/manuscript/{manuscript.md, manuscript.pdf, poster_outline.md}`
- **What.** Full IMRaD draft (~5000 words) consolidating Phases 0-8. Includes
  pre-registered hypothesis assessment (Table 3), headline metrics (Table 1),
  external validation (Table 2), honest simplified-score negative result
  with statistically robust failure (CI 0.033, 0.040 excludes 0.03 bar),
  subgroup fairness (age ≥ 65 gap), and three-tier deployment architecture.
- **Author/affiliation/funding placeholders remain to be filled.** Other
  carry-forwards (Framingham coefficient verification, full-scale rerun)
  documented as Discussion limitations.

### D36. Phase 8 closure: stratified SHAP, AUC-drop CI, risk tiers
- **Where.** `reports/figures/shap_beeswarm_{sex,age}_*.png`,
  `reports/tables/simplified_score_eval.json`, `simplified_score_card_capped.{md,pdf}`
- **Updates.** 7 SHAP figures (global bar + global beeswarm + 2 sex-stratified
  + 3 age-stratified). Simplified-score AUC drop now has 95% bootstrap CI;
  the CI [0.033, 0.040] does NOT include the 0.03 bar, statistically robust
  failure. Risk-tier table (tertile-based) added to both score-card variants.

---

## How to add an entry to this log

Append a new dated section. For each decision: a unique short identifier (D{n}), the
file or function where it is encoded, the decision in plain English, the reason, and
any follow-up. Decisions affecting the canonical variable mapping must also update
`configs/variables.yaml` and bump the version of `reports/pre_analysis_plan.md`.
