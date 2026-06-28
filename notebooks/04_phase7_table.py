"""Phase 7 — render the headline metrics into a publication-style markdown table.

Reads ``reports/tables/headline_metrics.csv`` and ``external_validation.csv`` and
emits ``reports/tables/phase7_publication_table.md`` for inclusion in the
manuscript.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES = REPO_ROOT / "reports" / "tables"


def _fmt_ci(point: float, low: float, high: float, decimals: int = 3) -> str:
    if pd.isna(point):
        return "—"
    if pd.isna(low) or pd.isna(high):
        return f"{point:.{decimals}f}"
    return f"{point:.{decimals}f} [{low:.{decimals}f}, {high:.{decimals}f}]"


def main() -> None:
    headline = TABLES / "headline_metrics.csv"
    external = TABLES / "external_validation.csv"
    if not headline.exists():
        print("missing headline_metrics.csv -- run `stroke evaluate` first")
        return
    h = pd.read_csv(headline)
    out_rows: list[str] = []
    out_rows.append("# Phase 7 — Headline Metrics on BRFSS Test Set + NHANES External\n")
    out_rows.append(
        "| Tier | Model | Strategy | ROC-AUC (95% CI) | PR-AUC (95% CI) | "
        "Brier | Sens@90% spec | cNRI vs Framingham | IDI vs Framingham |\n"
    )
    out_rows.append("|---|---|---|---|---|---|---|---|---|\n")
    for _, r in h.sort_values(["tier", "model", "strategy"]).iterrows():
        roc = _fmt_ci(r.get("roc_auc"), r.get("roc_auc_ci_low"), r.get("roc_auc_ci_high"))
        pr = _fmt_ci(r.get("pr_auc"), r.get("pr_auc_ci_low"), r.get("pr_auc_ci_high"))
        brier = f"{r.get('brier', float('nan')):.4f}"
        sens = f"{r.get('sens_at_90spec', float('nan')):.3f}"
        cnri = r.get("cNRI", float("nan"))
        idi = r.get("IDI_vs_baseline", float("nan"))
        out_rows.append(
            f"| {r.get('tier')} | {r.get('model')} | {r.get('strategy')} | "
            f"{roc} | {pr} | {brier} | {sens} | "
            f"{'—' if pd.isna(cnri) else f'{cnri:+.3f}'} | "
            f"{'—' if pd.isna(idi) else f'{idi:+.4f}'} |\n"
        )
    if external.exists():
        e = pd.read_csv(external)
        out_rows.append("\n## NHANES external validation\n")
        out_rows.append(
            "| Tier | Model | Strategy | ROC-AUC (95% CI) | PR-AUC (95% CI) | Brier | Sens@90% |\n"
        )
        out_rows.append("|---|---|---|---|---|---|---|\n")
        for _, r in e.sort_values(["model", "strategy"]).iterrows():
            roc = _fmt_ci(r.get("roc_auc"), r.get("roc_auc_ci_low"), r.get("roc_auc_ci_high"))
            pr = _fmt_ci(r.get("pr_auc"), r.get("pr_auc_ci_low"), r.get("pr_auc_ci_high"))
            brier = f"{r.get('brier', float('nan')):.4f}"
            sens = f"{r.get('sens_at_90spec', float('nan')):.3f}"
            out_rows.append(
                f"| {r.get('tier')} | {r.get('model')} | {r.get('strategy')} | "
                f"{roc} | {pr} | {brier} | {sens} |\n"
            )
    out_path = TABLES / "phase7_publication_table.md"
    out_path.write_text("".join(out_rows))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
