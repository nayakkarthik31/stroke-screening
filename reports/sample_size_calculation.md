# Sample Size Calculation — Riley et al. 2019 Criteria

Reference: Riley RD, Snell KIE, Ensor J, Burke DL, Harrell FE Jr, Moons KGM, Collins GS. Minimum sample size for developing a multivariable prediction model: Part II — binary and time-to-event outcomes. *Stat Med* 2019;38(7):1276–1296.

The four Riley criteria for binary-outcome prediction models jointly require sample size such that:

1. **Criterion 1 — Shrinkage.** Global shrinkage factor ≥ 0.9 (i.e., expected coefficient shrinkage ≤ 10%).
2. **Criterion 2 — Optimism.** Absolute difference between apparent and adjusted Nagelkerke R² ≤ 0.05.
3. **Criterion 3 — MAPE.** Mean absolute prediction error in predicted probabilities ≤ 0.05.
4. **Criterion 4 — Intercept precision.** Margin of error on the intercept ≤ 0.05.

A simplified "events per parameter" (EPP) rule of thumb (≥ 14 EPP for prediction models) is sometimes used as a sanity check but is *not* a substitute for the full four-criterion calculation. We compute both below.

---

## Assumed inputs (pre-data inspection)

These values are taken from published BRFSS summary statistics and prior literature, **not** from inspecting the harmonised dataset (which has not been built yet at Phase 0).

| Input | Value | Source |
|---|---|---|
| Expected outcome prevalence (φ) | 0.03 | CDC BRFSS Annual Summary Reports (≈3% adult self-reported stroke prevalence, 2021–2023) |
| Total candidate predictors | 12 (Tier A) / 16 (Tier B) | `configs/features_lowcost.yaml`, `configs/features_labs.yaml` |
| Effective parameter count after encoding | 25 (Tier A) / 30 (Tier B) | Approximate one-hot expansion of `race`, `smoking`, ordinals |
| Anticipated Cox-Snell R²_cs | 0.05 | Conservative literature estimate for stroke risk models with self-reported predictors |
| Total available sample size (BRFSS 2021–23) | ≈ 1,200,000 | CDC BRFSS Annual Files: ~400,000 respondents per cycle × 3 cycles |
| Expected events (φ × N) | ≈ 36,000 | Derived |

---

## Criterion-by-criterion calculation

### Criterion 4 (intercept precision) — most permissive

Required N for intercept margin of error δ = 0.05:

```
N_4 = (1.96² × φ × (1 − φ)) / δ²
    = (3.8416 × 0.03 × 0.97) / 0.0025
    = 0.11183 / 0.0025
    ≈ 45
```

**45 participants required.** Easily exceeded.

### Criterion 1 (shrinkage) — Riley et al. eqn 12

For shrinkage factor S = 0.9 with p parameters and Cox-Snell R²_cs:

```
N_1 ≈ p / [(S − 1) × ln(1 − R²_cs / S)]
    ≈ 25 / [(0.9 − 1) × ln(1 − 0.05 / 0.9)]
    ≈ 25 / [(−0.1) × ln(0.9444)]
    ≈ 25 / [(−0.1) × (−0.0572)]
    ≈ 25 / 0.00572
    ≈ 4,371
```

**≈ 4,400 participants required (Tier A).** Tier B (p ≈ 30) ≈ 5,245. Both exceeded by orders of magnitude.

### Criterion 2 (optimism) — Riley et al. eqn 13

```
N_2 ≈ p / [(R²_cs / (R²_cs + 0.05 × max_R²_cs)) × ln(1 − R²_cs / (R²_cs + 0.05 × max_R²_cs))]
```

For binary outcomes, max R²_cs = 1 − (φ^φ × (1−φ)^(1−φ))² ≈ 0.197 at φ = 0.03.

```
ratio = R²_cs / (R²_cs + 0.05 × 0.197) = 0.05 / (0.05 + 0.00985) = 0.05 / 0.05985 ≈ 0.8355
N_2  ≈ 25 / [0.8355 × ln(0.8355)]
     ≈ 25 / [0.8355 × (−0.1797)]
     ≈ 25 / (−0.1501)
     ≈ 166 (absolute value)
```

This formulation gives ≈ 170 participants for the absolute optimism criterion at our assumed R²_cs and prevalence. Easily exceeded.

### Criterion 3 (MAPE)

```
N_3 ≈ exp((−0.508 + 0.259 × ln(φ) + 0.504 × ln(p) − ln(MAPE)) / 0.544)
    ≈ exp((−0.508 + 0.259 × (−3.507) + 0.504 × ln(25) − ln(0.05)) / 0.544)
    ≈ exp((−0.508 − 0.908 + 1.622 + 2.996) / 0.544)
    ≈ exp(3.202 / 0.544)
    ≈ exp(5.886)
    ≈ 360
```

**≈ 360 participants required.** Easily exceeded.

### EPP sanity check

```
EPP = expected events / effective parameters
    = 36,000 / 25 = 1,440   (Tier A)
    = 36,000 / 30 = 1,200   (Tier B)
```

Both more than 80× the conventional 14-EPP rule.

---

## Conclusion

The binding criterion is Criterion 1 (shrinkage) at ≈ 4,400 (Tier A) or ≈ 5,245 (Tier B) participants. Our combined BRFSS 2021–23 sample is ≈ 1,200,000 — **270× the binding requirement**.

The Riley criteria do not impose a constraint on the design. Sample-size adequacy is comfortably satisfied for both predictor tiers under reasonable assumptions about prevalence and anticipated R²_cs.

### Caveats

- The R²_cs = 0.05 assumption is conservative; if the observed R²_cs is materially different, the required N would change but remains comfortably within the available data.
- The above calculation assumes random sampling. BRFSS uses complex sampling; effective sample size after survey-weight adjustment is somewhat smaller. Even with a design effect of 2–4, the criteria remain satisfied by two orders of magnitude.
- Calculation will be re-verified inside the Phase 2 EDA notebook against the harmonised cohort using the Python `pmsampsize` equivalent or a manual recomputation against the observed prevalence.

This file is part of the Phase 0 pre-registration and is committed to version control before any data is downloaded.

---

## Phase 2 reverification against observed BRFSS data

After ingestion (Phase 2), the realised BRFSS 2021-2023 combined cohort allows a
recomputation of the binding criterion against actual prevalence:

| Input | Pre-data assumption | Phase 2 observed | Source |
|---|---|---|---|
| Outcome prevalence (φ) | 0.03 | 0.0342 (weighted) | `reports/tables/eda_prevalence.csv` |
| Total available N | ≈ 1,200,000 | 1,290,683 | `data/interim/brfss.parquet` |
| Effective events | ≈ 36,000 | ≈ 44,000 | derived |
| Effective predictor count (Tier A) | 25 | 25 | unchanged |

Recomputing Criterion 1 (shrinkage, the binding one) with the observed prevalence:

```
N_1 ≈ p / [(S − 1) × ln(1 − R²_cs / S)]
    ≈ 25 / [(0.9 − 1) × ln(1 − 0.05 / 0.9)]
    ≈ 4,371
```

p and R²_cs are unchanged from the pre-data assumption, so the required N is also
unchanged. The observed N (1.29M) exceeds the binding requirement by **295×**.

**EPP on observed data:** 44,000 / 25 = 1,760 (Tier A) — 125× the 14-EPP rule.

Conclusion: the Riley criteria pass on observed data with even more headroom than
the pre-data calculation predicted. No design change is required.
