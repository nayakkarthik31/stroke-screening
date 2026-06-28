"""Apply the canonical variable mapping to a raw source dataframe.

Source-specific encodings are non-trivial (e.g., BRFSS ``_RFHYPE6`` is recoded so that
1 = No, 2 = Yes — the inverse of what's natural). All transformations live here so the
canonical schema (`configs/variables.yaml`) can stay declarative.

Codebook references:
- BRFSS 2023: https://www.cdc.gov/brfss/annual_data/2023/llcp_varlayout_23_onecolumn.html
- NHANES 2021-2023 (cycle L): https://wwwn.cdc.gov/Nchs/Nhanes/2021-2022/
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd

Source = Literal["brfss", "nhanes"]


# --- atomic transforms --------------------------------------------------------


def _binary(s: pd.Series, yes_codes: list[int], no_codes: list[int]) -> pd.Series:
    """Map yes_codes → 1, no_codes → 0, everything else → NaN."""
    out = pd.Series(np.nan, index=s.index, dtype=float)
    out[s.isin(yes_codes)] = 1.0
    out[s.isin(no_codes)] = 0.0
    return out


def _passthrough(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _ordinal(s: pd.Series, valid_max: int, missing_codes: tuple[int, ...] = (7, 9, 77, 99)) -> pd.Series:
    out = pd.to_numeric(s, errors="coerce")
    out = out.where((out >= 1) & (out <= valid_max) & ~out.isin(missing_codes))
    return out


# --- BRFSS-specific transforms ------------------------------------------------


_BRFSS_AGEG5YR_MIDPOINT = {
    1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52,
    8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 82,
}  # 14 = don't know/refused → NaN

_BRFSS_RACE = {
    1: "white", 2: "black", 3: "aian", 4: "asian", 5: "nhpi",
    6: "other", 7: "multiracial", 8: "hispanic",
}

_BRFSS_SEX = {1: "male", 2: "female"}

_BRFSS_SMOKER = {1: "current", 2: "current", 3: "former", 4: "never"}


def _brfss_age(s: pd.Series) -> pd.Series:
    return s.map(_BRFSS_AGEG5YR_MIDPOINT).astype(float)


def _brfss_bmi(s: pd.Series) -> pd.Series:
    """BRFSS ``_BMI5`` stores BMI × 100."""
    return _passthrough(s) / 100.0


def _brfss_sex(s: pd.Series) -> pd.Series:
    return s.map(_BRFSS_SEX)


def _brfss_race(s: pd.Series) -> pd.Series:
    return s.map(_BRFSS_RACE)


def _brfss_smoking(s: pd.Series) -> pd.Series:
    return s.map(_BRFSS_SMOKER)


def _brfss_diabetes(s: pd.Series) -> pd.Series:
    # 1 = Yes, 3 = No. Gestational (2) and pre-diabetes (4) treated as NaN
    # to keep the binary outcome unambiguous (documented in reports/decision_log.md).
    return _binary(s, yes_codes=[1], no_codes=[3])


# --- NHANES-specific transforms -----------------------------------------------


_NHANES_RACE = {
    1: "mexican_american", 2: "other_hispanic", 3: "white", 4: "black",
    6: "asian", 7: "other",  # 5 not used in RIDRETH3 cycle L
}


def _nhanes_race(s: pd.Series) -> pd.Series:
    return s.map(_NHANES_RACE)


def _nhanes_smoking(df: pd.DataFrame) -> pd.Series:
    """NHANES smoking status from SMQ020 + SMQ040.

    SMQ020 = 1 (ever smoked 100 cigs): currently smokes (SMQ040 in 1,2 → current; 3 → former)
    SMQ020 = 2 (never smoked 100 cigs): never
    Anything else → NaN.
    """
    smq020 = df.get("SMQ020")
    smq040 = df.get("SMQ040")
    if smq020 is None:
        return pd.Series(np.nan, index=df.index)
    out = pd.Series(np.nan, index=df.index, dtype=object)
    out[smq020 == 2] = "never"
    if smq040 is not None:
        out[(smq020 == 1) & (smq040.isin([1, 2]))] = "current"
        out[(smq020 == 1) & (smq040 == 3)] = "former"
    return out


# --- per-canonical-variable rules ---------------------------------------------

# Each rule: (canonical_name, transform). The transform is called with the source df.

Rule = tuple[str, Callable[[pd.DataFrame], pd.Series]]


def _col(src_col: str, fn: Callable[[pd.Series], pd.Series]) -> Callable[[pd.DataFrame], pd.Series]:
    """Wrap a single-column transform so it can be applied to a DataFrame."""

    def apply(df: pd.DataFrame) -> pd.Series:
        if src_col not in df.columns:
            return pd.Series(np.nan, index=df.index)
        return fn(df[src_col])

    return apply


BRFSS_RULES: list[Rule] = [
    ("stroke",        _col("CVDSTRK3", lambda s: _binary(s, [1], [2]))),
    ("age",           _col("_AGEG5YR", _brfss_age)),
    ("sex",           _col("SEXVAR",   _brfss_sex)),
    ("race",          _col("_RACE",    _brfss_race)),
    ("bmi",           _col("_BMI5",    _brfss_bmi)),
    ("hypertension",  _col("_RFHYPE6", lambda s: _binary(s, [2], [1]))),
    ("diabetes",      _col("DIABETE4", _brfss_diabetes)),
    ("smoking",       _col("_SMOKER3", _brfss_smoking)),
    ("heavy_drink",   _col("_RFDRHV7", lambda s: _binary(s, [2], [1]))),
    ("phys_activity", _col("EXERANY2", lambda s: _binary(s, [1], [2]))),
    ("education",     _col("EDUCA",    lambda s: _ordinal(s, valid_max=6))),
    ("income",        _col("INCOME3",  lambda s: _ordinal(s, valid_max=11))),
    ("gen_health",    _col("GENHLTH",  lambda s: _ordinal(s, valid_max=5))),
    ("prior_chd",     _col("CVDCRHD4", lambda s: _binary(s, [1], [2]))),
    ("prior_mi",      _col("CVDINFR4", lambda s: _binary(s, [1], [2]))),
    ("survey_weight", _col("_LLCPWT",  _passthrough)),
    ("survey_psu",    _col("_PSU",     _passthrough)),
    ("survey_stratum",_col("_STSTR",   _passthrough)),
]

NHANES_RULES: list[Rule] = [
    ("stroke",        _col("MCQ160F", lambda s: _binary(s, [1], [2]))),
    ("age",           _col("RIDAGEYR", _passthrough)),
    ("sex",           _col("RIAGENDR", lambda s: s.map({1: "male", 2: "female"}))),
    ("race",          _col("RIDRETH3", _nhanes_race)),
    ("bmi",           _col("BMXBMI",   _passthrough)),
    ("hypertension",  _col("BPQ020",   lambda s: _binary(s, [1], [2]))),
    ("diabetes",      _col("DIQ010",   lambda s: _binary(s, [1], [2]))),
    ("smoking",       _nhanes_smoking),  # needs two columns
    ("heavy_drink",   _col("ALQ151",   lambda s: _binary(s, [1], [2]))),
    ("phys_activity", _col("PAQ650",   lambda s: _binary(s, [1], [2]))),
    ("education",     _col("DMDEDUC2", lambda s: _ordinal(s, valid_max=5))),
    ("income",        _col("INDFMPIR", _passthrough)),
    ("gen_health",    _col("HUQ010",   lambda s: _ordinal(s, valid_max=5))),
    ("prior_chd",     _col("MCQ160C",  lambda s: _binary(s, [1], [2]))),
    ("prior_mi",      _col("MCQ160E",  lambda s: _binary(s, [1], [2]))),
    ("pregnancy",     _col("RIDEXPRG", lambda s: _binary(s, [1], [2]))),
    # Lab tier
    ("total_cholesterol", _col("LBXTC",  _passthrough)),
    ("hdl_cholesterol",   _col("LBDHDD", _passthrough)),
    ("hba1c",             _col("LBXGH",  _passthrough)),
    ("creatinine",        _col("LBXSCR", _passthrough)),
    # Survey design
    ("survey_weight",  _col("WTMEC2YR", _passthrough)),
    ("survey_psu",     _col("SDMVPSU",  _passthrough)),
    ("survey_stratum", _col("SDMVSTRA", _passthrough)),
]

RULES_BY_SOURCE: dict[Source, list[Rule]] = {
    "brfss": BRFSS_RULES,
    "nhanes": NHANES_RULES,
}


def harmonize(df: pd.DataFrame, source: Source, variables_yaml: Path | None = None) -> pd.DataFrame:
    """Apply the canonical mapping to ``df`` from ``source``. Returns a new DataFrame
    with canonical column names. Columns absent from ``df`` are filled with NaN."""
    rules = RULES_BY_SOURCE[source]
    out = pd.DataFrame(index=df.index)
    for canonical, fn in rules:
        out[canonical] = fn(df)
    out["source"] = source
    return out
