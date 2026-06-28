"""Parse NHANES XPT files into a harmonized parquet table.

NHANES ships per-component XPT files per cycle that share a ``SEQN`` identifier.
This module merges the components for each cycle (L = 2021-2023; P = pre-pandemic
2017-March 2020) and applies the canonical harmonization.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from stroke.data.harmonize import harmonize

log = logging.getLogger(__name__)

# Component → list of source columns we need from that file.
# Component names are matched against filename stems (case-insensitive).
NHANES_COMPONENT_COLUMNS: dict[str, list[str]] = {
    "DEMO":   ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "INDFMPIR",
               "RIDEXPRG", "WTMEC2YR", "SDMVPSU", "SDMVSTRA"],
    "BMX":    ["SEQN", "BMXBMI"],
    "BPXO":   ["SEQN"],   # BP measurements; outcome of hypertension already in BPQ
    "BPQ":    ["SEQN", "BPQ020"],
    "DIQ":    ["SEQN", "DIQ010"],
    "SMQ":    ["SEQN", "SMQ020", "SMQ040"],
    "ALQ":    ["SEQN", "ALQ151"],
    "PAQ":    ["SEQN", "PAQ650"],
    "MCQ":    ["SEQN", "MCQ160F", "MCQ160C", "MCQ160E"],
    "TCHOL":  ["SEQN", "LBXTC"],
    "HDL":    ["SEQN", "LBDHDD"],
    "GHB":    ["SEQN", "LBXGH"],
    "BIOPRO": ["SEQN", "LBXSCR"],
    "HUQ":    ["SEQN", "HUQ010"],   # general health (cycle-specific file; may be absent)
    "INQ":    ["SEQN"],              # income detail (kept for completeness)
}


def _stem(p: Path) -> str:
    """Return uppercase filename stem without _L / P_ markers, e.g. DEMO_L → DEMO, P_DEMO → DEMO."""
    name = p.stem.upper()
    if name.endswith("_L"):
        return name[:-2]
    if name.startswith("P_"):
        return name[2:]
    return name


def _read_cycle(files: list[Path], cycle_label: str) -> pd.DataFrame:
    """Merge all component XPT files for one cycle on SEQN; return raw merged frame."""
    merged: pd.DataFrame | None = None
    for f in files:
        component = _stem(f)
        cols = NHANES_COMPONENT_COLUMNS.get(component)
        if not cols:
            log.info("skip unrecognized component: %s", f.name)
            continue
        df = pd.read_sas(str(f), format="xport")
        present = [c for c in cols if c in df.columns]
        df = df[present].copy()
        if "SEQN" not in df.columns:
            log.warning("%s lacks SEQN; skipping", f.name)
            continue
        df = df.drop_duplicates(subset=["SEQN"])
        log.info("cycle %s: %s -> %d rows × %d cols", cycle_label, f.name, len(df), len(df.columns))
        merged = df if merged is None else merged.merge(df, on="SEQN", how="outer")
    if merged is None:
        raise FileNotFoundError(f"no recognized NHANES files for cycle {cycle_label}")
    return merged


def _split_cycles(nhanes_dir: Path) -> dict[str, list[Path]]:
    cycles: dict[str, list[Path]] = {"L": [], "P": []}
    for p in sorted(nhanes_dir.iterdir()):
        if p.suffix.upper() != ".XPT":
            continue
        name = p.stem.upper()
        if name.startswith("P_"):
            cycles["P"].append(p)
        elif name.endswith("_L"):
            cycles["L"].append(p)
    return cycles


def run(raw_dir: Path, out_dir: Path, variables_yaml: Path | None = None) -> Path:
    """Load NHANES XPT files from ``raw_dir/nhanes/``, harmonize, write parquet."""
    nhanes_dir = raw_dir / "nhanes"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "nhanes.parquet"

    cycles = _split_cycles(nhanes_dir)
    frames: list[pd.DataFrame] = []
    for cycle_label, files in cycles.items():
        if not files:
            log.warning("no files for NHANES cycle %s; skipping", cycle_label)
            continue
        raw = _read_cycle(files, cycle_label)
        harm = harmonize(raw, source="nhanes")
        harm["cycle"] = cycle_label
        frames.append(harm)

    if not frames:
        raise FileNotFoundError(f"no NHANES cycles ingested from {nhanes_dir}")

    out = pd.concat(frames, ignore_index=True)
    log.info("NHANES harmonized: %d rows × %d cols across %d cycles",
             len(out), len(out.columns), len(frames))
    out.to_parquet(out_path, index=False)
    log.info("wrote %s", out_path)
    return out_path
