"""Phase 2 EDA — produces the headline EDA tables and figures.

Run as a script:
    PYTHONPATH=src python notebooks/01_eda.py

Outputs:
    reports/tables/eda_prevalence.csv
    reports/tables/eda_missingness.csv
    reports/tables/eda_univariate_odds_ratios.csv
    reports/figures/eda_missingness_heatmap.png
    reports/figures/eda_prevalence_by_age.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERIM = REPO_ROOT / "data" / "interim"
TABLES = REPO_ROOT / "reports" / "tables"
FIGURES = REPO_ROOT / "reports" / "figures"

TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def weighted_prev(df: pd.DataFrame) -> float:
    sub = df.dropna(subset=["stroke", "survey_weight"])
    if not len(sub):
        return float("nan")
    return float((sub["stroke"] * sub["survey_weight"]).sum() / sub["survey_weight"].sum())


def _or_2x2(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """Crude OR with Woolf 95% CI for a 2x2 table. Zeros guarded with +0.5."""
    a, b, c, d = max(a, 1), max(b, 1), max(c, 1), max(d, 1)
    OR = (a * d) / (b * c)
    se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    lo = float(np.exp(np.log(OR) - 1.96 * se))
    hi = float(np.exp(np.log(OR) + 1.96 * se))
    return float(OR), lo, hi


def univariate_or(df: pd.DataFrame, predictor: str) -> list[dict]:
    """Return one or more OR rows. Categorical/ordinal predictors are expanded
    into level-vs-reference rows (reference = largest level)."""
    sub = df.dropna(subset=["stroke", predictor])
    if not len(sub):
        return [{"predictor": predictor, "level": None, "n": 0,
                 "OR": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}]

    # Categorical (string) predictor: level vs reference (largest group)
    if sub[predictor].dtype.kind in "OUS":
        counts = sub[predictor].value_counts()
        ref = counts.index[0]
        rows = []
        for level in counts.index:
            if level == ref:
                continue
            mask = sub[predictor].isin([level, ref])
            s = sub[mask]
            a = int(((s[predictor] == level) & (s["stroke"] == 1)).sum())
            b = int(((s[predictor] == level) & (s["stroke"] == 0)).sum())
            c = int(((s[predictor] == ref)   & (s["stroke"] == 1)).sum())
            d = int(((s[predictor] == ref)   & (s["stroke"] == 0)).sum())
            OR, lo, hi = _or_2x2(a, b, c, d)
            rows.append({"predictor": predictor, "level": f"{level} vs {ref}",
                         "n": int(len(s)), "OR": OR, "ci_low": lo, "ci_high": hi})
        return rows or [{"predictor": predictor, "level": "single-level",
                         "n": int(len(sub)), "OR": float("nan"),
                         "ci_low": float("nan"), "ci_high": float("nan")}]

    # Numeric / binary
    vals = set(sub[predictor].dropna().unique().tolist())
    if vals.issubset({0.0, 1.0}):
        a = int(((sub[predictor] == 1) & (sub["stroke"] == 1)).sum())
        b = int(((sub[predictor] == 1) & (sub["stroke"] == 0)).sum())
        c = int(((sub[predictor] == 0) & (sub["stroke"] == 1)).sum())
        d = int(((sub[predictor] == 0) & (sub["stroke"] == 0)).sum())
        OR, lo, hi = _or_2x2(a, b, c, d)
        return [{"predictor": predictor, "level": "yes vs no",
                 "n": int(len(sub)), "OR": OR, "ci_low": lo, "ci_high": hi}]

    med = float(sub[predictor].median())
    hi_grp = sub[sub[predictor] > med]
    lo_grp = sub[sub[predictor] <= med]
    a = int(hi_grp["stroke"].sum())
    b = int((1 - hi_grp["stroke"]).sum())
    c = int(lo_grp["stroke"].sum())
    d = int((1 - lo_grp["stroke"]).sum())
    OR, ci_lo, ci_hi = _or_2x2(a, b, c, d)
    return [{"predictor": predictor, "level": f"> {med:.1f} (median split)",
             "n": int(len(sub)), "OR": OR, "ci_low": ci_lo, "ci_high": ci_hi}]


# US 2000 standard population weights by age band (CDC standard).
US_STANDARD_2000 = {
    "<45": 0.65,   # 18-44
    "45-64": 0.22,
    ">=65": 0.13,
}


def age_standardized_prev(df: pd.DataFrame) -> float:
    """Compute direct age-standardised prevalence using US 2000 standard weights."""
    sub = df.dropna(subset=["stroke", "age"])
    bands = [("<45", 0, 44.999), ("45-64", 45, 64), (">=65", 65, 999)]
    total = 0.0
    for label, lo, hi in bands:
        s = sub[(sub["age"] >= lo) & (sub["age"] <= hi)]
        if len(s):
            total += float(s["stroke"].mean()) * US_STANDARD_2000[label]
    return total


def main() -> None:
    rows: list[dict] = []
    for source_label, path in [("brfss", INTERIM / "brfss.parquet"),
                               ("nhanes", INTERIM / "nhanes.parquet")]:
        if not path.exists():
            print(f"skip {source_label}: {path} not found")
            continue
        df = pd.read_parquet(path)
        adults = df[df["age"] >= 18].copy() if "age" in df.columns else df.copy()
        n = len(adults)
        with_outcome = adults.dropna(subset=["stroke"])
        prev_unw = float(with_outcome["stroke"].mean()) if len(with_outcome) else float("nan")
        prev_w = weighted_prev(adults)

        # Overall row
        rows.append({"source": source_label, "subgroup": "all_adults",
                     "n": n, "n_with_outcome": len(with_outcome),
                     "prevalence_unweighted": prev_unw,
                     "prevalence_weighted": prev_w})

        # By age band
        for label, lo, hi in [("<45", 0, 44.999), ("45-64", 45, 64), (">=65", 65, 999)]:
            sub = adults[(adults["age"] >= lo) & (adults["age"] <= hi)]
            w = weighted_prev(sub)
            rows.append({"source": source_label, "subgroup": f"age_{label}",
                         "n": len(sub), "n_with_outcome": int(sub["stroke"].notna().sum()),
                         "prevalence_unweighted": float(sub["stroke"].mean())
                                                  if sub["stroke"].notna().any() else float("nan"),
                         "prevalence_weighted": w})

        # By sex
        for s_label in ("male", "female"):
            sub = adults[adults["sex"] == s_label]
            w = weighted_prev(sub)
            rows.append({"source": source_label, "subgroup": f"sex_{s_label}",
                         "n": len(sub), "n_with_outcome": int(sub["stroke"].notna().sum()),
                         "prevalence_unweighted": float(sub["stroke"].mean())
                                                  if sub["stroke"].notna().any() else float("nan"),
                         "prevalence_weighted": w})

    prev_df = pd.DataFrame(rows)
    prev_df.to_csv(TABLES / "eda_prevalence.csv", index=False)
    print(f"wrote {TABLES / 'eda_prevalence.csv'}")
    print(prev_df.to_string(index=False))

    # --- Missingness ----------------------------------------------------------
    miss_rows = []
    for source_label, path in [("brfss", INTERIM / "brfss.parquet"),
                               ("nhanes", INTERIM / "nhanes.parquet")]:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        for col in df.columns:
            miss_rows.append({"source": source_label, "variable": col,
                              "n_missing": int(df[col].isna().sum()),
                              "pct_missing": float(df[col].isna().mean() * 100)})
    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(TABLES / "eda_missingness.csv", index=False)
    print(f"wrote {TABLES / 'eda_missingness.csv'}")

    # --- Univariate ORs (BRFSS only; richer sample) ---------------------------
    if (INTERIM / "brfss.parquet").exists():
        b = pd.read_parquet(INTERIM / "brfss.parquet")
        all_predictors = ("age", "bmi", "sex", "race", "smoking",
                          "hypertension", "diabetes", "phys_activity",
                          "heavy_drink", "education", "income", "gen_health",
                          "prior_chd", "prior_mi")
        or_rows: list[dict] = []
        for p in all_predictors:
            if p in b.columns:
                or_rows.extend(univariate_or(b, p))
        or_df = pd.DataFrame(or_rows)
        or_df.to_csv(TABLES / "eda_univariate_odds_ratios.csv", index=False)
        print(f"wrote {TABLES / 'eda_univariate_odds_ratios.csv'}")
        print(or_df.to_string(index=False))

    # --- Age-standardized NHANES prevalence check ----------------------------
    if (INTERIM / "nhanes.parquet").exists():
        n_df = pd.read_parquet(INTERIM / "nhanes.parquet")
        adults = n_df[n_df["age"] >= 18]
        crude = adults["stroke"].mean() if adults["stroke"].notna().any() else float("nan")
        w_prev = weighted_prev(adults)
        std_prev = age_standardized_prev(adults)
        rows = [{"metric": "NHANES crude (unweighted)", "value": float(crude)},
                {"metric": "NHANES survey-weighted", "value": float(w_prev)},
                {"metric": "NHANES age-standardized (US 2000)", "value": float(std_prev)}]
        pd.DataFrame(rows).to_csv(TABLES / "eda_nhanes_prevalence_check.csv", index=False)
        print(f"\nNHANES prevalence checks:")
        for r in rows:
            print(f"  {r['metric']}: {r['value']*100:.2f}%")

    # --- Figures --------------------------------------------------------------
    # Prevalence by age (BRFSS weighted)
    if (INTERIM / "brfss.parquet").exists():
        b = pd.read_parquet(INTERIM / "brfss.parquet")
        b = b.dropna(subset=["stroke", "age", "survey_weight"])
        bands = [(20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 80), (80, 90)]
        prevs = []
        labels = []
        for lo, hi in bands:
            sub = b[(b["age"] >= lo) & (b["age"] < hi)]
            if len(sub) < 100:
                continue
            p = (sub["stroke"] * sub["survey_weight"]).sum() / sub["survey_weight"].sum()
            prevs.append(p * 100)
            labels.append(f"{lo}–{hi-1}")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(labels, prevs, color="#4a6fa5")
        ax.set_ylabel("Stroke prevalence (%, weighted)")
        ax.set_xlabel("Age band")
        ax.set_title("BRFSS 2021 — stroke prevalence by age band (survey-weighted)")
        fig.tight_layout()
        fig.savefig(FIGURES / "eda_prevalence_by_age.png", dpi=120)
        plt.close(fig)
        print(f"wrote {FIGURES / 'eda_prevalence_by_age.png'}")

    # Missingness heatmap (combined view)
    parts = []
    for source_label, path in [("brfss", INTERIM / "brfss.parquet"),
                               ("nhanes", INTERIM / "nhanes.parquet")]:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        miss_pct = df.isna().mean() * 100
        miss_pct.name = source_label
        parts.append(miss_pct)
    if parts:
        miss_mat = pd.concat(parts, axis=1).fillna(100.0)  # var absent → 100% missing
        miss_mat = miss_mat.sort_values(by=miss_mat.columns[0], ascending=False)
        fig, ax = plt.subplots(figsize=(7, max(4, len(miss_mat) * 0.22)))
        im = ax.imshow(miss_mat.values, aspect="auto", cmap="Reds", vmin=0, vmax=100)
        ax.set_xticks(range(len(miss_mat.columns)))
        ax.set_xticklabels(miss_mat.columns)
        ax.set_yticks(range(len(miss_mat)))
        ax.set_yticklabels(miss_mat.index, fontsize=8)
        ax.set_title("% missing per variable")
        fig.colorbar(im, ax=ax, label="% missing")
        fig.tight_layout()
        fig.savefig(FIGURES / "eda_missingness_heatmap.png", dpi=120)
        plt.close(fig)
        print(f"wrote {FIGURES / 'eda_missingness_heatmap.png'}")


if __name__ == "__main__":
    main()
