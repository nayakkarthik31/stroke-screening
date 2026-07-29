"""Reference unpenalised binomial GLM on the full held-out BRFSS test set.

This mirrors the R analysis the supervisor ran on `test_preview.csv` (n=1000,
164 complete cases after na.omit) but scaled up to the full test parquet
(n=235,571 rows, ~7,127 stroke cases). It produces:

- Coefficient table with SEs, z, p, odds ratios, 95 % Wald CI
- Sequential (Type I) deviance ANOVA in the same variable order as the
  supervisor's R formula
- Overall likelihood-ratio test (full vs null)
- Column-wise VIF plus Fox–Monette GVIF^(1/(2*df)) for factor variables to
  match R's car::vif output

Outputs land in `reports/tables/reference_glm_*.csv`. Run with:

    PYTHONPATH=src .venv/bin/python notebooks/08_reference_glm.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("reference_glm")

REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_PARQUET = REPO_ROOT / "data" / "processed" / "test.parquet"
OUT_DIR = REPO_ROOT / "reports" / "tables"

FORMULA = (
    "stroke ~ age + sex + race + bmi + hypertension + diabetes + smoking "
    "+ heavy_drink + phys_activity + education + income + gen_health"
)
PREDICTORS_IN_ORDER = [
    "age", "sex", "race", "bmi", "hypertension", "diabetes",
    "smoking", "heavy_drink", "phys_activity", "education",
    "income", "gen_health",
]


def _fit(formula: str, df: pd.DataFrame):
    return smf.glm(formula=formula, data=df, family=sm.families.Binomial(), missing="drop").fit()


def coefficient_table(model) -> pd.DataFrame:
    params = model.params
    se = model.bse
    z = params / se
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    ci = model.conf_int()
    or_ = np.exp(params)
    or_low = np.exp(ci[0])
    or_high = np.exp(ci[1])
    return pd.DataFrame(
        {
            "term": params.index,
            "estimate": params.values,
            "std_error": se.values,
            "z": z.values,
            "p_value": p,
            "odds_ratio": or_.values,
            "or_ci_low": or_low.values,
            "or_ci_high": or_high.values,
        }
    ).reset_index(drop=True)


def sequential_anova(df: pd.DataFrame) -> pd.DataFrame:
    """Type I deviance table: fit models cumulatively in the supervisor's order."""
    keep = ["stroke"] + PREDICTORS_IN_ORDER
    df = df[keep].dropna().copy()
    log.info("sequential ANOVA sample: n=%d, positives=%d", len(df), int(df["stroke"].sum()))

    rhs_terms: list[str] = ["1"]
    prev = _fit(f"stroke ~ {' + '.join(rhs_terms)}", df)
    rows = [
        {
            "term": "NULL",
            "df": 0,
            "deviance": 0.0,
            "resid_df": int(prev.df_resid),
            "resid_deviance": float(prev.deviance),
            "p_value": np.nan,
        }
    ]
    for term in PREDICTORS_IN_ORDER:
        rhs_terms.append(term)
        curr = _fit(f"stroke ~ {' + '.join(rhs_terms[1:])}", df)
        d_dev = float(prev.deviance - curr.deviance)
        d_df = int(prev.df_resid - curr.df_resid)
        p = float(stats.chi2.sf(d_dev, d_df)) if d_df > 0 else np.nan
        rows.append(
            {
                "term": term,
                "df": d_df,
                "deviance": d_dev,
                "resid_df": int(curr.df_resid),
                "resid_deviance": float(curr.deviance),
                "p_value": p,
            }
        )
        prev = curr
    return pd.DataFrame(rows)


def likelihood_ratio_test(model_full, df: pd.DataFrame) -> dict:
    """LR test of the full model vs an intercept-only model on the same sample."""
    null = _fit("stroke ~ 1", df)
    stat = 2.0 * (model_full.llf - null.llf)
    df_diff = int(model_full.df_model - null.df_model)
    p = float(stats.chi2.sf(stat, df_diff))
    return {
        "logLik_full": float(model_full.llf),
        "logLik_null": float(null.llf),
        "df_full": int(model_full.df_model + 1),
        "df_null": int(null.df_model + 1),
        "chisq": float(stat),
        "df_diff": df_diff,
        "p_value": p,
    }


def variance_inflation(design: pd.DataFrame) -> pd.DataFrame:
    """Column-wise VIF on the design matrix (patsy-expanded)."""
    rows = []
    corr = design.corr().to_numpy()
    for i, name in enumerate(design.columns):
        # standard VIF via correlation-matrix inverse diagonal
        try:
            vif = float(np.linalg.inv(corr)[i, i])
        except np.linalg.LinAlgError:
            vif = float("nan")
        rows.append({"design_column": name, "vif": vif})
    return pd.DataFrame(rows)


def generalized_vif(design: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame:
    """Fox & Monette (1992) GVIF for grouped design columns.

    GVIF = det(R11) * det(R22) / det(R), where R11 covers the columns for the
    predictor of interest and R22 covers all others. GVIF^(1/(2*df)) makes the
    number comparable across scalar and factor predictors — this is what R's
    car::vif prints in its third column.
    """
    R = design.corr().to_numpy()
    cols = list(design.columns)
    rows = []
    for predictor, group_cols in groups.items():
        idx = [cols.index(c) for c in group_cols if c in cols]
        if not idx:
            continue
        other = [i for i in range(len(cols)) if i not in idx]
        R11 = R[np.ix_(idx, idx)]
        R22 = R[np.ix_(other, other)]
        try:
            det_R11 = float(np.linalg.det(R11))
            det_R22 = float(np.linalg.det(R22))
            det_R = float(np.linalg.det(R))
            if det_R == 0:
                gvif = float("nan")
            else:
                gvif = (det_R11 * det_R22) / det_R
        except np.linalg.LinAlgError:
            gvif = float("nan")
        df = len(idx)
        gvif_scaled = gvif ** (1.0 / (2.0 * df)) if gvif > 0 else float("nan")
        rows.append(
            {
                "predictor": predictor,
                "df": df,
                "GVIF": gvif,
                "GVIF^(1/(2*df))": gvif_scaled,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(TEST_PARQUET)
    log.info("test parquet: n=%d, prevalence=%.4f", len(test), test["stroke"].mean())

    # ----- complete-case (na.omit) subset -----
    keep = ["stroke"] + PREDICTORS_IN_ORDER
    cc = test[keep].dropna().copy()
    log.info(
        "complete-case: n=%d (%.2f %% of test), positives=%d, prev=%.4f",
        len(cc),
        100 * len(cc) / len(test),
        int(cc["stroke"].sum()),
        cc["stroke"].mean(),
    )
    if cc["stroke"].sum() < 30:
        raise SystemExit("too few positives after na.omit for stable inference")

    # ----- fit full model -----
    log.info("fitting full GLM ...")
    model = _fit(FORMULA, cc)
    log.info("model fit: deviance=%.2f, AIC=%.2f, df_resid=%d", model.deviance, model.aic, int(model.df_resid))

    coefs = coefficient_table(model)
    coefs.to_csv(OUT_DIR / "reference_glm_coefficients.csv", index=False)
    log.info("wrote reference_glm_coefficients.csv (%d rows)", len(coefs))

    # ----- sequential ANOVA -----
    log.info("computing sequential ANOVA (13 nested fits)...")
    anova = sequential_anova(cc)
    anova.to_csv(OUT_DIR / "reference_glm_anova.csv", index=False)
    log.info("wrote reference_glm_anova.csv")

    # ----- LR test -----
    lr = likelihood_ratio_test(model, cc)
    lr_df = pd.DataFrame([lr])
    lr_df.to_csv(OUT_DIR / "reference_glm_lrtest.csv", index=False)
    log.info(
        "LR test: chisq=%.2f, df=%d, p=%.4g", lr["chisq"], lr["df_diff"], lr["p_value"]
    )

    # ----- VIF / GVIF -----
    design = model.model.exog
    design_cols = model.model.exog_names
    design_df = pd.DataFrame(design, columns=design_cols).drop(columns="Intercept")
    vif = variance_inflation(design_df)
    vif.to_csv(OUT_DIR / "reference_glm_vif.csv", index=False)
    log.info("wrote reference_glm_vif.csv (%d rows)", len(vif))

    # groups for GVIF (R's car::vif output style)
    groups: dict[str, list[str]] = {}
    for pred in PREDICTORS_IN_ORDER:
        matched = [c for c in design_df.columns if c == pred or c.startswith(f"{pred}[") or c.startswith(f"C({pred})")]
        if matched:
            groups[pred] = matched
    gvif = generalized_vif(design_df, groups)
    gvif.to_csv(OUT_DIR / "reference_glm_gvif.csv", index=False)
    log.info("wrote reference_glm_gvif.csv (%d rows)", len(gvif))

    # ----- header summary for the writeup -----
    with (OUT_DIR / "reference_glm_summary.txt").open("w") as f:
        f.write(f"Sample: n={len(cc)}, positives={int(cc['stroke'].sum())}, prev={cc['stroke'].mean():.4f}\n")
        f.write(f"Deviance: null={2*abs(lr['logLik_null']):.2f}, residual={model.deviance:.2f}\n")
        f.write(f"AIC: {model.aic:.2f}\n")
        f.write(f"LR test: chisq={lr['chisq']:.2f}, df={lr['df_diff']}, p={lr['p_value']:.3e}\n")
    log.info("done")


if __name__ == "__main__":
    main()
