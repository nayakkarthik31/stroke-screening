"""Per-subgroup discrimination, with fairness-gap flagging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def subgroup_auc_table(
    y_true: pd.Series,
    y_score: pd.Series,
    groups: pd.DataFrame,
    gap_threshold: float = 0.05,
) -> pd.DataFrame:
    """Per-subgroup ROC-AUC table with overall reference and a `flag_gap` column."""
    rows: list[dict] = []
    overall_auc = float(roc_auc_score(y_true, y_score))
    rows.append({
        "subgroup_var": "overall", "level": "all",
        "n": int(len(y_true)), "n_positives": int(y_true.sum()),
        "auc": overall_auc, "gap_vs_overall": 0.0, "flag_gap": False,
    })

    for col in groups.columns:
        for level, sub_idx in groups.groupby(col).groups.items():
            if len(sub_idx) < 50 or y_true.loc[sub_idx].sum() < 10:
                continue
            try:
                auc = float(roc_auc_score(y_true.loc[sub_idx], y_score.loc[sub_idx]))
            except ValueError:
                continue
            gap = abs(auc - overall_auc)
            rows.append({
                "subgroup_var": col, "level": str(level),
                "n": int(len(sub_idx)), "n_positives": int(y_true.loc[sub_idx].sum()),
                "auc": auc, "gap_vs_overall": gap,
                "flag_gap": gap > gap_threshold,
            })
    return pd.DataFrame(rows)


def run(processed_dir: Path, out_dir: Path) -> Path:
    """Compute subgroup AUC for each trained lowcost model on the BRFSS test set."""
    import json
    import joblib

    out_dir.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(processed_dir / "test.parquet")
    y_test = test["stroke"].astype(int)

    # Age bands per pre_analysis_plan §13
    age_band = pd.Series(
        pd.cut(test["age"], bins=[-np.inf, 45, 64, np.inf],
               labels=["<45", "45-64", ">=65"]),
        index=test.index,
    )
    groups = pd.DataFrame({
        "age_band": age_band.astype(str),
        "sex": test["sex"].astype(str),
        "race": test["race"].astype(str),
    })

    rows: list[dict] = []
    models_dir = processed_dir / "models"
    for mp in sorted(models_dir.glob("lowcost__*.metrics.json")):
        meta = json.loads(mp.read_text())
        if "error" in meta:
            continue
        pkl = mp.with_suffix("").with_suffix(".joblib")
        if not pkl.exists():
            continue
        pipe = joblib.load(pkl)
        try:
            feature_cols = list(getattr(pipe, "feature_names_in_", []))
            if not feature_cols:
                from stroke.features.pipeline import get_feature_list
                config_dir = Path(__file__).resolve().parents[3] / "configs"
                feature_cols = [c for c in get_feature_list(meta["tier"], config_dir) if c in test.columns]
            X = test[feature_cols]
            proba = pd.Series(pipe.predict_proba(X)[:, 1], index=test.index)
            sub = subgroup_auc_table(y_test, proba, groups, gap_threshold=0.05)
            sub.insert(0, "model_stem", mp.stem.replace(".metrics", ""))
            sub.insert(1, "model", meta["model"])
            sub.insert(2, "strategy", meta["strategy"])
            rows.append(sub)
        except Exception as e:
            print(f"failed subgroup eval for {mp.stem}: {e}")

    if rows:
        out = pd.concat(rows, ignore_index=True)
        csv_path = out_dir / "subgroup_auc.csv"
        out.to_csv(csv_path, index=False)
        return csv_path
    return out_dir / "subgroup_auc.csv"
