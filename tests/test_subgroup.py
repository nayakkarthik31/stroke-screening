"""Tests for stroke.evaluation.subgroup."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stroke.evaluation.subgroup import subgroup_auc_table


def test_subgroup_auc_table_includes_overall_row() -> None:
    rng = np.random.default_rng(0)
    n = 1000
    y_true = pd.Series((rng.random(n) < 0.05).astype(int))
    y_score = pd.Series(rng.uniform(0, 1, n))
    groups = pd.DataFrame({"sex": rng.choice(["male", "female"], n)})
    table = subgroup_auc_table(y_true, y_score, groups)
    assert (table["subgroup_var"] == "overall").any()


def test_subgroup_auc_flags_large_gap() -> None:
    rng = np.random.default_rng(1)
    n = 2000
    y_true = pd.Series((rng.random(n) < 0.05).astype(int))
    # Make the score perfectly discriminating for "male" but random for "female"
    sex = rng.choice(["male", "female"], n)
    score = np.where(sex == "male",
                     np.where(y_true == 1, 0.95, 0.05),
                     rng.uniform(0, 1, n))
    y_score = pd.Series(score)
    groups = pd.DataFrame({"sex": sex})
    table = subgroup_auc_table(y_true, y_score, groups, gap_threshold=0.05)
    flagged = table[table["flag_gap"]]
    assert len(flagged) > 0
