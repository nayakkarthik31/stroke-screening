# Low-Cost Stroke Screening Score Card
_Sullivan-style integer-point screening score derived from the lowcost logistic-regression model._

**Pre-registered acceptance bar:** ≤ 0.03 ROC-AUC drop vs full model.
**Result:** AUC drop = 0.0364 (95% CI 0.0331 – 0.0396). **Passes bar: False.**

## Performance
| Metric | Value |
|---|---|
| ROC-AUC (integer score) | 0.747 |
| ROC-AUC (full LR) | 0.784 |
| AUC drop (95% CI) | 0.0364 (0.0331, 0.0396) |
| CI includes the 0.03 bar? | False |
| n (test) | 235,571 |
| Score range | -132 to 673 |

## Points by Risk Factor
Sum the points for every applicable row. The total is the screening score.

| Risk factor | Points |
|---|---:|
| age_80+ | +386 |
| age_70-79 | +317 |
| age_60-69 | +264 |
| age_50-59 | +214 |
| age_40-49 | +123 |
| smoking_current | +119 |
| diabetes | +89 |
| hypertension | +72 |
| smoking_former | +38 |
| bmi_35+ | +7 |
| bmi_30-34.9 | +3 |
| sex_male | -1 |
| bmi_25-29.9 | -4 |
| heavy_drink | -58 |
| phys_activity | -69 |

## Risk Tiers (tertile-based)
| Tier | Score range |
|---|---|
| Low | -132 to 121 |
| Moderate | 122 to 266 |
| High | 267 to 673 |

## How to use
1. Sum the applicable points to obtain the screening score.
2. Look up the corresponding risk tier in the table above.
3. **Research / screening support only.** Not a clinical decision tool. Framingham comparison pending coefficient verification (see decision_log.md D18, D31).
