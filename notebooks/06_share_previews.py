"""Export human-readable preview material for the supervisor review pack.

For each cleaned parquet in `data/interim/` and `data/processed/`, write:
- A first-1000-row CSV preview that opens directly in Excel.
- A consolidated `schema.csv` summarising per-column dtype, missing rate, and
  unique-value count across all five parquets.

Additionally, dump `configs/variables.yaml` into a flat
`variable_dictionary.csv` mapping each canonical variable to its BRFSS and
NHANES source column, type, and missing codes.

Outputs land in `data/processed/previews/`.

Run after `make cohort`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("share_previews")

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERIM = REPO_ROOT / "data" / "interim"
PROCESSED = REPO_ROOT / "data" / "processed"
PREVIEW_DIR = PROCESSED / "previews"
CONFIG_PATH = REPO_ROOT / "configs" / "variables.yaml"

PARQUETS = [
    ("brfss_interim", INTERIM / "brfss.parquet"),
    ("nhanes_interim", INTERIM / "nhanes.parquet"),
    ("train", PROCESSED / "train.parquet"),
    ("test", PROCESSED / "test.parquet"),
    ("external_nhanes", PROCESSED / "external_nhanes.parquet"),
]

PREVIEW_ROWS = 1000


def write_row_previews() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    for label, path in PARQUETS:
        if not path.exists():
            log.warning("missing parquet, skipping: %s", path)
            continue
        df = pd.read_parquet(path)
        preview = df.head(PREVIEW_ROWS)
        out = PREVIEW_DIR / f"{label}_preview.csv"
        preview.to_csv(out, index=False)
        log.info("wrote %s (%d rows × %d cols)", out.name, len(preview), preview.shape[1])


def write_schema_sheet() -> None:
    rows: list[dict] = []
    for label, path in PARQUETS:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        n = len(df)
        for col in df.columns:
            series = df[col]
            n_missing = int(series.isna().sum())
            pct_missing = round(100.0 * n_missing / n, 2) if n else 0.0
            try:
                n_unique = int(series.nunique(dropna=True))
            except TypeError:
                n_unique = -1
            sample = series.dropna()
            sample_value = sample.iloc[0] if len(sample) else ""
            rows.append(
                {
                    "file": label,
                    "column": col,
                    "dtype": str(series.dtype),
                    "n_rows": n,
                    "n_missing": n_missing,
                    "pct_missing": pct_missing,
                    "n_unique": n_unique,
                    "sample_value": sample_value,
                }
            )
    schema = pd.DataFrame(rows)
    out = PREVIEW_DIR / "schema.csv"
    schema.to_csv(out, index=False)
    log.info("wrote %s (%d rows)", out.name, len(schema))


def write_variable_dictionary() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    skip_keys = {"survey_design", "missing_codes"}
    rows: list[dict] = []
    for canonical, spec in cfg.items():
        if canonical in skip_keys or not isinstance(spec, dict):
            continue
        rows.append(
            {
                "canonical_name": canonical,
                "brfss_column": spec.get("brfss", ""),
                "nhanes_column": spec.get("nhanes", ""),
                "type": spec.get("type", ""),
                "notes": _notes_for(spec),
            }
        )
    survey = cfg.get("survey_design", {})
    for src in ("brfss", "nhanes"):
        block = survey.get(src, {})
        for role, col in block.items():
            rows.append(
                {
                    "canonical_name": f"survey_{role}",
                    "brfss_column": col if src == "brfss" else "",
                    "nhanes_column": col if src == "nhanes" else "",
                    "type": "survey_design",
                    "notes": f"{src.upper()} {role} column, carried verbatim",
                }
            )
    missing = cfg.get("missing_codes", {})
    if missing:
        rows.append(
            {
                "canonical_name": "_missing_codes",
                "brfss_column": ",".join(str(c) for c in missing.get("brfss", [])),
                "nhanes_column": ",".join(str(c) for c in missing.get("nhanes", [])),
                "type": "convention",
                "notes": "Sentinel codes converted to NaN before encoding",
            }
        )
    out = PREVIEW_DIR / "variable_dictionary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("wrote %s (%d rows)", out.name, len(rows))


def _notes_for(spec: dict) -> str:
    parts: list[str] = []
    if "encoding" in spec:
        parts.append("recoded via encoding map")
    if "brfss_midpoint" in spec:
        parts.append("BRFSS bins mapped to midpoints")
    if "brfss_transform" in spec:
        parts.append(f"BRFSS transform: {spec['brfss_transform']}")
    if "levels" in spec:
        parts.append("levels: " + ", ".join(spec["levels"]))
    return "; ".join(parts)


def main() -> None:
    write_row_previews()
    write_schema_sheet()
    write_variable_dictionary()
    log.info("preview material written to %s", PREVIEW_DIR)


if __name__ == "__main__":
    main()
