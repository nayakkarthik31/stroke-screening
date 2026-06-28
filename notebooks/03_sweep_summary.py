"""Phase 6 — summarize the training sweep into a single comparison table.

Reads every ``data/processed/models/*.metrics.json`` and produces
``reports/tables/sweep_summary.csv`` plus a console-friendly pivot.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS = REPO_ROOT / "data" / "processed" / "models"
TABLES = REPO_ROOT / "reports" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    rows = []
    for p in sorted(MODELS.glob("*.metrics.json")):
        m = json.loads(p.read_text())
        if "error" in m:
            continue
        rows.append({
            "tier": m.get("tier"),
            "model": m.get("model"),
            "strategy": m.get("strategy"),
            "best_pr_auc_cv": float(m.get("best_pr_auc_cv", float("nan"))),
            "n_train": int(m.get("n_train", 0)),
            "train_prevalence": float(m.get("train_prevalence", float("nan"))),
            "n_iter": int(m.get("n_iter", 0)),
            "elapsed_seconds": float(m.get("elapsed_seconds", float("nan"))),
        })
    if not rows:
        print(f"no metrics files found under {MODELS}")
        return
    df = pd.DataFrame(rows).sort_values(["tier", "model", "strategy"]).reset_index(drop=True)
    out = TABLES / "sweep_summary.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}  ({len(df)} runs)")
    print()
    print(df.to_string(index=False))
    if "tier" in df and "model" in df and "strategy" in df:
        print()
        print("PR-AUC pivot (rows = model, cols = strategy, lowcost tier):")
        sub = df[df["tier"] == "lowcost"]
        if len(sub):
            print(sub.pivot_table(index="model", columns="strategy",
                                   values="best_pr_auc_cv").round(4).to_string())


if __name__ == "__main__":
    main()
