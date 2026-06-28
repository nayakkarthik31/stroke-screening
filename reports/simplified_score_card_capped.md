# Low-Cost Stroke Screening Score Card
_Sullivan-style integer-point screening score derived from the lowcost logistic-regression model._

**Pre-registered acceptance bar:** ≤ 0.03 ROC-AUC drop vs full model.
**Result:** AUC drop = 0.0385 (95% CI 0.0351 – 0.0418). **Passes bar: False.**

## Performance
| Metric | Value |
|---|---|
| ROC-AUC (integer score) | 0.745 |
| ROC-AUC (full LR) | 0.784 |
| AUC drop (95% CI) | 0.0385 (0.0351, 0.0418) |
| CI includes the 0.03 bar? | False |
| n (test) | 235,571 |
| Score range | -4 to 17 |

## Points by Risk Factor
Sum the points for every applicable row. The total is the screening score.

| Risk factor | Points |
|---|---:|
| age_80+ | +10 |
| age_70-79 | +8 |
| age_60-69 | +7 |
| age_50-59 | +6 |
| age_40-49 | +3 |
| smoking_current | +3 |
| hypertension | +2 |
| diabetes | +2 |
| smoking_former | +1 |
| bmi_25-29.9 | +0 |
| bmi_30-34.9 | +0 |
| bmi_35+ | +0 |
| sex_male | +0 |
| heavy_drink | -2 |
| phys_activity | -2 |

## Risk Tiers (tertile-based)
| Tier | Score range |
|---|---|
| Low | -4 to 3 |
| Moderate | 4 to 7 |
| High | 8 to 17 |

## How to use
1. Sum the applicable points to obtain the screening score.
2. Look up the corresponding risk tier in the table above.
3. **Research / screening support only.** Not a clinical decision tool. Framingham comparison pending coefficient verification (see decision_log.md D18, D31).
