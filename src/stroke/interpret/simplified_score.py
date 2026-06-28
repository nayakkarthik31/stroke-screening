"""Derive a Sullivan-style integer-point screening score from the low-cost LR.

Procedure:
  1. Discretize age (10-year bands) and BMI (WHO categories).
  2. Refit a logistic regression on the discretized + binary feature set on the
     BRFSS *training* fold.
  3. Apply Sullivan-style rounding: divide each coefficient by the smallest
     non-zero coefficient, round to integers → integer points per feature level.
  4. Score the BRFSS test set with the integer score (sum of per-level points).
  5. Compute ROC-AUC of the integer score and compare to the full LR model.
  6. Apply the pre-registered acceptance bar: ≤ 0.03 ROC-AUC drop → pass.

Output:
  reports/tables/simplified_score_card.csv  -- the per-level point table
  reports/tables/simplified_score_eval.json  -- AUCs, acceptance result
  reports/simplified_score_card.md           -- one-page reference card source
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

log = logging.getLogger(__name__)

# Discretisation bands per pre_analysis_plan §15.
AGE_BINS = [-np.inf, 40, 50, 60, 70, 80, np.inf]
AGE_LABELS = ["<40", "40-49", "50-59", "60-69", "70-79", "80+"]
BMI_BINS = [-np.inf, 25.0, 30.0, 35.0, np.inf]
BMI_LABELS = ["<25", "25-29.9", "30-34.9", "35+"]

# Binary predictors carried through unchanged.
BINARY_FEATURES = ["hypertension", "diabetes", "heavy_drink", "phys_activity"]

# Categorical predictors collapsed to indicator levels (no reference dropped here;
# Sullivan rounding handles the relative scaling).
CATEGORICAL_FEATURES = {
    "sex": ["male"],                         # reference: female
    "smoking": ["current", "former"],        # reference: never
}

ACCEPTANCE_BAR_AUC_DROP = 0.03  # per pre_analysis_plan §15


# --- discretisation ----------------------------------------------------------


def discretize(df: pd.DataFrame) -> pd.DataFrame:
    """Return a binary-indicator DataFrame ready for LR fitting / scoring."""
    out = pd.DataFrame(index=df.index)
    age_band = pd.cut(df["age"].astype(float), bins=AGE_BINS, labels=AGE_LABELS, right=False)
    for label in AGE_LABELS[1:]:    # reference = <40
        out[f"age_{label}"] = (age_band == label).astype(int)
    bmi_band = pd.cut(df["bmi"].astype(float), bins=BMI_BINS, labels=BMI_LABELS, right=False)
    for label in BMI_LABELS[1:]:    # reference = <25
        out[f"bmi_{label}"] = (bmi_band == label).astype(int)
    for f in BINARY_FEATURES:
        if f in df.columns:
            out[f] = (df[f] == 1).astype(int)
    for cat, levels in CATEGORICAL_FEATURES.items():
        if cat in df.columns:
            for level in levels:
                out[f"{cat}_{level}"] = (df[cat] == level).astype(int)
    return out


# --- Sullivan rounding -------------------------------------------------------


def sullivan_round(coefs: dict[str, float], max_abs_points: int | None = None) -> dict[str, int]:
    """Round each coefficient to integer points relative to the smallest non-zero
    absolute coefficient. Negative coefficients (protective factors) get negative
    points so the score remains additive.

    If ``max_abs_points`` is set, choose the divisor so that the largest absolute
    coefficient maps to exactly that many points (a "capped" Sullivan variant).
    """
    abs_coefs = [abs(c) for c in coefs.values() if abs(c) > 1e-9]
    if not abs_coefs:
        return {k: 0 for k in coefs}
    if max_abs_points is not None and max_abs_points > 0:
        base_unit = max(abs_coefs) / float(max_abs_points)
    else:
        base_unit = min(abs_coefs)
    return {k: int(round(c / base_unit)) for k, c in coefs.items()}


# --- core API ----------------------------------------------------------------


def fit_simplified_score(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    C: float = 1.0,
    max_abs_points: int | None = None,
) -> dict:
    """Fit the simplified-score LR on the training fold and return the score card."""
    X = discretize(train_df).fillna(0).astype(int)
    keep = ~np.isnan(y_train)
    X = X.loc[keep] if hasattr(y_train, "loc") else X[keep]
    y = y_train[keep]
    lr = LogisticRegression(C=C, max_iter=2000, solver="saga")
    lr.fit(X, y)
    raw_coefs = {name: float(c) for name, c in zip(X.columns, lr.coef_[0])}
    points = sullivan_round(raw_coefs, max_abs_points=max_abs_points)
    intercept = float(lr.intercept_[0])
    return {
        "feature_names": list(X.columns),
        "raw_coefficients": raw_coefs,
        "integer_points": points,
        "intercept": intercept,
        "C": C,
        "max_abs_points": max_abs_points,
    }


def apply_simplified_score(test_df: pd.DataFrame, card: dict) -> pd.Series:
    """Compute the integer score for each row in test_df."""
    X = discretize(test_df).fillna(0).astype(int)
    # Use only the columns the card knows; missing ones contribute 0.
    score = pd.Series(0, index=X.index, dtype=int)
    for col, pts in card["integer_points"].items():
        if col in X.columns:
            score = score + X[col] * pts
    return score


def evaluate_simplified_score(
    test_df: pd.DataFrame,
    y_test: np.ndarray,
    card: dict,
    full_model_score: np.ndarray | None = None,
    n_bootstrap: int = 500,
    rng_seed: int = 2026,
) -> dict:
    """Score the test set; report ROC-AUC, the acceptance-bar result, and
    bootstrap 95% CI on the AUC-drop estimate."""
    int_score = apply_simplified_score(test_df, card).values.astype(float)
    keep = ~np.isnan(y_test)
    y = y_test[keep] if isinstance(y_test, np.ndarray) else y_test.values[keep]
    s = int_score[keep]
    auc_score = float(roc_auc_score(y, s))
    out = {
        "auc_integer_score": auc_score,
        "min_score": int(int_score.min()),
        "max_score": int(int_score.max()),
        "mean_score": float(int_score.mean()),
        "n_test": int(len(y)),
        "acceptance_bar_auc_drop": ACCEPTANCE_BAR_AUC_DROP,
    }
    if full_model_score is not None:
        full = full_model_score[keep] if len(full_model_score) == len(int_score) else full_model_score
        auc_full = float(roc_auc_score(y, full))
        delta = auc_full - auc_score
        # Bootstrap CI on the paired AUC-drop estimate
        rng = np.random.default_rng(rng_seed)
        n = len(y)
        drops = np.empty(n_bootstrap)
        for i in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            if y[idx].sum() == 0 or y[idx].sum() == n:
                drops[i] = np.nan
                continue
            try:
                drops[i] = roc_auc_score(y[idx], full[idx]) - roc_auc_score(y[idx], s[idx])
            except ValueError:
                drops[i] = np.nan
        finite = drops[np.isfinite(drops)]
        lo, hi = (float(np.quantile(finite, 0.025)),
                  float(np.quantile(finite, 0.975))) if len(finite) else (float("nan"), float("nan"))
        out.update({
            "auc_full_model": auc_full,
            "auc_drop": float(delta),
            "auc_drop_ci_low": lo,
            "auc_drop_ci_high": hi,
            "passes_acceptance_bar": bool(delta <= ACCEPTANCE_BAR_AUC_DROP),
            "ci_includes_acceptance_bar": bool(lo <= ACCEPTANCE_BAR_AUC_DROP <= hi),
        })
    return out


# --- card writers ------------------------------------------------------------


def write_card_csv(card: dict, out_path: Path) -> Path:
    rows = []
    for name, raw in card["raw_coefficients"].items():
        rows.append({
            "feature_level": name,
            "raw_coef": raw,
            "integer_points": card["integer_points"].get(name, 0),
        })
    df = pd.DataFrame(rows).sort_values("integer_points", ascending=False)
    df.to_csv(out_path, index=False)
    return out_path


def _risk_tiers_from_quantiles(int_scores: np.ndarray) -> dict[str, tuple[int, int]]:
    """Tertile-based low / moderate / high tiers from the realised score distribution."""
    q33, q67 = np.quantile(int_scores, [1 / 3, 2 / 3])
    lo = int(int_scores.min())
    hi = int(int_scores.max())
    return {
        "low":      (lo, int(np.floor(q33))),
        "moderate": (int(np.floor(q33)) + 1, int(np.floor(q67))),
        "high":     (int(np.floor(q67)) + 1, hi),
    }


def write_card_markdown(card: dict, eval_result: dict, out_path: Path,
                         int_scores: np.ndarray | None = None) -> Path:
    pts = card["integer_points"]
    drop = eval_result.get("auc_drop", float("nan"))
    ci_lo = eval_result.get("auc_drop_ci_low", float("nan"))
    ci_hi = eval_result.get("auc_drop_ci_high", float("nan"))
    passes = eval_result.get("passes_acceptance_bar", False)
    lines = [
        "# Low-Cost Stroke Screening Score Card\n",
        "_Sullivan-style integer-point screening score derived from the lowcost ",
        "logistic-regression model._\n\n",
        "**Pre-registered acceptance bar:** ≤ 0.03 ROC-AUC drop vs full model.\n",
        f"**Result:** AUC drop = {drop:.4f} (95% CI {ci_lo:.4f} – {ci_hi:.4f}). ",
        f"**Passes bar: {passes}.**\n",
        "\n## Performance\n",
        "| Metric | Value |\n|---|---|\n",
        f"| ROC-AUC (integer score) | {eval_result.get('auc_integer_score', float('nan')):.3f} |\n",
        f"| ROC-AUC (full LR) | {eval_result.get('auc_full_model', float('nan')):.3f} |\n",
        f"| AUC drop (95% CI) | {drop:.4f} ({ci_lo:.4f}, {ci_hi:.4f}) |\n",
        f"| CI includes the 0.03 bar? | {eval_result.get('ci_includes_acceptance_bar', False)} |\n",
        f"| n (test) | {eval_result.get('n_test', 0):,} |\n",
        f"| Score range | {eval_result.get('min_score', 0)} to {eval_result.get('max_score', 0)} |\n",
        "\n## Points by Risk Factor\n",
        "Sum the points for every applicable row. The total is the screening score.\n\n",
        "| Risk factor | Points |\n|---|---:|\n",
    ]
    for k, v in sorted(pts.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v:+d} |\n")
    if int_scores is not None and len(int_scores):
        tiers = _risk_tiers_from_quantiles(int_scores.astype(int))
        lines.append("\n## Risk Tiers (tertile-based)\n")
        lines.append("| Tier | Score range |\n|---|---|\n")
        for name, (lo_t, hi_t) in tiers.items():
            lines.append(f"| {name.capitalize()} | {lo_t} to {hi_t} |\n")
    lines.append("\n## How to use\n")
    lines.append("1. Sum the applicable points to obtain the screening score.\n")
    lines.append("2. Look up the corresponding risk tier in the table above.\n")
    lines.append("3. **Research / screening support only.** Not a clinical decision tool. ")
    lines.append("Framingham comparison pending coefficient verification (see ")
    lines.append("decision_log.md D18, D31).\n")
    out_path.write_text("".join(lines))
    return out_path


# --- orchestrator ------------------------------------------------------------


def run(processed_dir: Path, out_dir: Path) -> Path:
    """Phase 8 deliverable: derive the score, evaluate vs full LR, emit artifacts."""
    import joblib
    import json as _json

    configs_dir = Path(__file__).resolve().parents[3] / "configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(processed_dir / "train.parquet")
    test = pd.read_parquet(processed_dir / "test.parquet")
    y_train = train["stroke"].astype(float).values
    y_test = test["stroke"].astype(float).values

    # Step 1: fit simplified score on training cohort (pre-registered primary)
    card = fit_simplified_score(train, y_train)
    # Step 1b (post-hoc, clearly labeled): a "capped" variant with max_abs_points=10
    # — Sullivan rounding with a fixed max-point cap, easier to use clinically.
    card_capped = fit_simplified_score(train, y_train, max_abs_points=10)

    # Step 2: load best lowcost LR for comparison (full model score)
    best_lr_path = processed_dir / "models" / "lowcost__logistic_regression__none.joblib"
    full_score = None
    if best_lr_path.exists():
        from stroke.features.pipeline import get_feature_list
        pipe = joblib.load(best_lr_path)
        feat = getattr(pipe, "feature_names_in_", None)
        cols = list(feat) if feat is not None and len(feat) else \
               [c for c in get_feature_list("lowcost", configs_dir) if c in test.columns]
        full_score = pipe.predict_proba(test[cols])[:, 1]

    # Step 3: evaluate
    result = evaluate_simplified_score(test, y_test, card, full_model_score=full_score)
    result_capped = evaluate_simplified_score(test, y_test, card_capped, full_model_score=full_score)
    log.info("simplified (primary)  : %s", result)
    log.info("simplified (capped 10): %s", result_capped)

    # Step 4: persist artifacts (with risk-tier tables based on observed scores)
    int_scores_primary = apply_simplified_score(test, card).values
    int_scores_capped = apply_simplified_score(test, card_capped).values
    write_card_csv(card, tables / "simplified_score_card.csv")
    write_card_csv(card_capped, tables / "simplified_score_card_capped.csv")
    write_card_markdown(card, result, out_dir / "simplified_score_card.md",
                         int_scores=int_scores_primary)
    write_card_markdown(card_capped, result_capped, out_dir / "simplified_score_card_capped.md",
                         int_scores=int_scores_capped)
    (tables / "simplified_score_eval.json").write_text(_json.dumps({
        "primary_pre_registered": result,
        "capped_post_hoc_max_points_10": result_capped,
    }, indent=2))
    return out_dir / "simplified_score_card.md"
