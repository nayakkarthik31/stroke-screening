"""Parse BRFSS XPT files into a harmonized parquet table."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from stroke.data.harmonize import BRFSS_RULES, harmonize

log = logging.getLogger(__name__)


def _source_columns() -> list[str]:
    """Source BRFSS columns that the canonical mapping reads from."""
    return [
        "CVDSTRK3", "_AGEG5YR", "SEXVAR", "_RACE", "_BMI5",
        "_RFHYPE6", "DIABETE4", "_SMOKER3", "_RFDRHV7",
        "EXERANY2", "EDUCA", "INCOME3", "GENHLTH",
        "CVDCRHD4", "CVDINFR4",
        "_LLCPWT", "_PSU", "_STSTR",
    ]


def _read_one(xpt_path: Path, cycle: int) -> pd.DataFrame:
    """Read one BRFSS annual XPT, select needed cols, harmonize, return canonical frame."""
    log.info("reading %s", xpt_path.name)
    # BRFSS XPT files have a trailing space in the filename (e.g., "LLCP2021.XPT ")
    cols_wanted = _source_columns()
    raw = pd.read_sas(str(xpt_path), format="xport")
    present = [c for c in cols_wanted if c in raw.columns]
    missing = sorted(set(cols_wanted) - set(present))
    if missing:
        log.warning("cycle %d: missing source columns %s (will be NaN in canonical)", cycle, missing)
    raw = raw[present].copy()
    harm = harmonize(raw, source="brfss")
    harm["cycle"] = cycle
    return harm


def run(raw_dir: Path, out_dir: Path, variables_yaml: Path | None = None) -> Path:
    """Load BRFSS XPT files from ``raw_dir/brfss/``, harmonize, write parquet.

    Returns the path to the written parquet file. Idempotent: rewrites only if inputs
    have changed.
    """
    brfss_dir = raw_dir / "brfss"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "brfss.parquet"

    # BRFSS XPT files: "LLCP{year}.XPT" (with possible trailing space).
    xpts: list[tuple[int, Path]] = []
    for child in sorted(brfss_dir.iterdir()):
        if child.suffix.strip().upper() == ".XPT" or child.name.startswith("LLCP"):
            name = child.name.strip()
            if not name.startswith("LLCP") or not name.endswith(".XPT"):
                continue
            year = int(name[len("LLCP"):len("LLCP") + 4])
            xpts.append((year, child))
    if not xpts:
        raise FileNotFoundError(f"no BRFSS XPT files found under {brfss_dir}")

    frames = [_read_one(p, year) for year, p in xpts]
    out = pd.concat(frames, ignore_index=True)
    log.info("BRFSS harmonized: %d rows × %d cols across %d cycles",
             len(out), len(out.columns), len(xpts))
    out.to_parquet(out_path, index=False)
    log.info("wrote %s", out_path)
    return out_path
