# Poster Outline — Low-Cost Stroke Screening with Open Public-Health Data

Single landscape page, 4 columns left-to-right.

## Column 1 — Background and Objectives
- One sentence: stroke is #2 killer; access to advanced screening limited.
- Question: can routinely-collected predictors support low-cost screening?
- Three pre-registered hypotheses (H1–H3).

## Column 2 — Methods
- Data: BRFSS 2021–2023 (n = 1,177,855) + NHANES cycle L (n = 7,191)
- Pre-registered analysis plan committed 2026-06-18 (git timestamp shown)
- 3 estimators × 2 tiers × 4 imbalance strategies = 24 runs
- PR-AUC selection, 5-fold stratified CV, bootstrap 95% CIs
- Subgroup AUC (age / sex / race), 0.05 fairness flag
- Sullivan-style simplified score with ≤ 0.03 acceptance bar
- TRIPOD+AI 2024 reporting

## Column 3 — Results
- ROC overlay figure (top 5 lowcost + Framingham)
- Bar chart of ROC-AUC by model
- Table: best lowcost ROC-AUC = 0.786, external NHANES = 0.793
- **H1 met.** Framingham placeholder = 0.737.
- **H3 NOT met:** simplified score AUC drop = 0.0365 (95% CI 0.033–0.040)
- Subgroup gap: age ≥ 65 AUC = 0.67 vs 0.78 overall

## Column 4 — Discussion and Architecture
- Three-tier deployment architecture diagram:
  - Tier 1 (this work): annual screening
  - Tier 2 (future): wearable AFib detection
  - Tier 3 (future): continuous BP/HRV monitoring
- Limitations: self-report outcome (PROBAST HIGH), UNVERIFIED Framingham coefficients, smoke-scale hp budget
- Code + data both open (CC-BY 4.0)
- QR code → repository

## Acknowledgments
- Faculty supervisor; CDC for BRFSS/NHANES public release; TRIPOD+AI authors.

## Figures to include
1. CONSORT cohort flow (BRFSS)
2. ROC overlay (top 5 + Framingham)
3. Subgroup AUC table or bar chart
4. Simplified score card (small inset)
5. SHAP summary bar
6. Deployment architecture diagram (Tier 1 → 2 → 3)
