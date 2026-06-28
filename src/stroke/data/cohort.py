"""Apply cohort inclusion/exclusion rules and persist deterministic train/test splits.

Reads harmonized parquet from ``data/interim/{brfss,nhanes}.parquet`` and writes
``data/processed/{train,test}.parquet`` plus a JSON sidecar describing splits and
a CONSORT-style flow diagram counting drops at each filter.

The cohort is built per the rules pinned in ``configs/cohort.yaml`` (frozen at
Phase 0). Random seed comes from the same config to guarantee determinism.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from stroke.config import load_yaml

log = logging.getLogger(__name__)


@dataclass
class FlowStep:
    """One row in the CONSORT-style flow diagram."""

    label: str
    n_in: int
    n_out: int
    dropped: int = field(init=False)

    def __post_init__(self) -> None:
        self.dropped = self.n_in - self.n_out


def _apply_filter(
    df: pd.DataFrame,
    mask: pd.Series,
    label: str,
    flow: list[FlowStep],
) -> pd.DataFrame:
    """Apply boolean ``mask`` (True = keep) and record the drop in ``flow``."""
    n_in = len(df)
    out = df[mask].copy()
    flow.append(FlowStep(label=label, n_in=n_in, n_out=len(out)))
    return out


def build_cohort(
    df: pd.DataFrame,
    source_label: str,
    cohort_cfg: dict,
) -> tuple[pd.DataFrame, list[FlowStep]]:
    """Apply inclusion + exclusion rules from ``cohort_cfg`` to a harmonized frame.

    Returns the filtered frame and a list of FlowStep records describing each drop.
    """
    flow: list[FlowStep] = [FlowStep(label=f"{source_label}: harmonized rows", n_in=len(df), n_out=len(df))]
    out = df.copy()

    # --- Inclusion --------------------------------------------------------------
    min_age = cohort_cfg["inclusion"]["min_age"]
    out = _apply_filter(out, out["age"] >= min_age, f"keep age ≥ {min_age}", flow)

    # --- Exclusions -------------------------------------------------------------
    excl = cohort_cfg["exclusion"]
    if excl.get("drop_missing_outcome", True):
        out = _apply_filter(out, out["stroke"].notna(), "drop missing outcome", flow)

    if excl.get("drop_pregnancy", True) and "pregnancy" in out.columns:
        # pregnancy NaN means "not asked" (men, non-targeted ages) → keep.
        # pregnancy == 1 means currently pregnant → drop.
        out = _apply_filter(out, out["pregnancy"] != 1, "drop pregnancy (NHANES only)", flow)

    pp = cohort_cfg["primary_prevention"]
    if pp.get("drop_prior_mi", True) and "prior_mi" in out.columns:
        out = _apply_filter(out, out["prior_mi"] != 1, "drop prior MI (primary prevention)", flow)
    if pp.get("drop_prior_chd", True) and "prior_chd" in out.columns:
        out = _apply_filter(out, out["prior_chd"] != 1, "drop prior CHD (primary prevention)", flow)

    return out, flow


def stratified_split(
    df: pd.DataFrame,
    test_size: float,
    seed: int,
    stratify_by: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df[stratify_by],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def _flow_to_records(flow: Iterable[FlowStep]) -> list[dict]:
    return [{"step": s.label, "n_in": s.n_in, "n_out": s.n_out, "dropped": s.dropped}
            for s in flow]


def _emit_flow_figure(flow: list[FlowStep], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_boxes = len(flow)
    fig, ax = plt.subplots(figsize=(8, max(3, n_boxes * 0.9)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, n_boxes + 1)
    ax.axis("off")
    ax.set_title(title, fontsize=12, weight="bold")

    for i, step in enumerate(reversed(flow)):
        y = i + 0.5
        # Cohort box
        ax.add_patch(plt.Rectangle((3, y - 0.35), 4, 0.7, fill=False, edgecolor="black", linewidth=1.2))
        ax.text(5, y, f"{step.label}\nn = {step.n_out:,}", ha="center", va="center", fontsize=9)
        if step.dropped > 0:
            # Excluded annotation to the right
            ax.text(7.4, y + 0.35, f"− {step.dropped:,} excluded", ha="left", va="center",
                    fontsize=8, style="italic", color="#555")
        # Arrow down to next box (skip last)
        if i < n_boxes - 1:
            ax.annotate("", xy=(5, y + 0.65), xytext=(5, y + 0.95),
                        arrowprops=dict(arrowstyle="->", color="black"))
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote flow diagram: %s", path)


def run(interim_dir: Path, out_dir: Path, config_path: Path) -> dict:
    """Build the analytic cohort and persist train/test splits.

    Returns the splits manifest as a dict.
    """
    cfg = load_yaml(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- BRFSS development cohort ----------------------------------------------
    brfss_path = interim_dir / "brfss.parquet"
    if not brfss_path.exists():
        raise FileNotFoundError(f"missing {brfss_path}; run `stroke ingest` first")
    brfss = pd.read_parquet(brfss_path)
    brfss_cohort, brfss_flow = build_cohort(brfss, "BRFSS", cfg)
    log.info("BRFSS cohort: %d rows after filters", len(brfss_cohort))

    # --- NHANES external-validation cohort ------------------------------------
    nhanes_path = interim_dir / "nhanes.parquet"
    nhanes_cohort = None
    nhanes_flow: list[FlowStep] = []
    if nhanes_path.exists():
        nhanes = pd.read_parquet(nhanes_path)
        nhanes_cohort, nhanes_flow = build_cohort(nhanes, "NHANES", cfg)
        log.info("NHANES cohort: %d rows after filters", len(nhanes_cohort))

    # --- Stratified split on BRFSS --------------------------------------------
    splits_cfg = cfg["splits"]
    seed = int(splits_cfg["random_seed"])
    train, test = stratified_split(
        brfss_cohort,
        test_size=float(splits_cfg["test_size"]),
        seed=seed,
        stratify_by=str(splits_cfg["stratify_by"]),
    )
    log.info("split: %d train / %d test (test_size=%.2f, seed=%d)",
             len(train), len(test), float(splits_cfg["test_size"]), seed)

    # --- Persist --------------------------------------------------------------
    train.to_parquet(out_dir / "train.parquet", index=False)
    test.to_parquet(out_dir / "test.parquet", index=False)
    if nhanes_cohort is not None:
        nhanes_cohort.to_parquet(out_dir / "external_nhanes.parquet", index=False)

    def prevalence(d: pd.DataFrame) -> float:
        s = d["stroke"].dropna()
        return float(s.mean()) if len(s) else float("nan")

    import hashlib
    import sklearn as _sklearn

    def _hash_split(d: pd.DataFrame) -> str:
        """Hash the row-index ordering of the split for cross-machine determinism."""
        # Hash on first-column values + length; deterministic for the same seed
        # given the same sklearn random sampler version.
        canonical_cols = [c for c in ("cycle", "age", "sex", "bmi") if c in d.columns]
        if not canonical_cols:
            return "no-canonical-cols"
        return hashlib.sha256(
            pd.util.hash_pandas_object(d[canonical_cols], index=False).values.tobytes()
        ).hexdigest()[:16]

    manifest = {
        "config_path": str(config_path),
        "random_seed": seed,
        "test_size": float(splits_cfg["test_size"]),
        "cv_folds": int(splits_cfg["cv_folds"]),
        "stratify_by": str(splits_cfg["stratify_by"]),
        "tool_versions": {
            "python": ".".join(map(str, __import__("sys").version_info[:3])),
            "sklearn": _sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "split_hashes": {
            "train_first4cols_sha256_16": _hash_split(train),
            "test_first4cols_sha256_16": _hash_split(test),
        },
        "brfss": {
            "n_train": len(train),
            "n_test": len(test),
            "prevalence_train": prevalence(train),
            "prevalence_test": prevalence(test),
            "flow": _flow_to_records(brfss_flow),
        },
        "nhanes": {
            "n": len(nhanes_cohort) if nhanes_cohort is not None else 0,
            "prevalence": prevalence(nhanes_cohort) if nhanes_cohort is not None else None,
            "flow": _flow_to_records(nhanes_flow),
        },
    }
    (out_dir / "splits.json").write_text(json.dumps(manifest, indent=2))
    log.info("wrote splits.json")

    # --- Flow diagrams --------------------------------------------------------
    figures_dir = Path(__file__).resolve().parents[3] / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    _emit_flow_figure(brfss_flow, figures_dir / "cohort_flow_brfss.png",
                      "BRFSS development cohort — participant flow")
    if nhanes_flow:
        _emit_flow_figure(nhanes_flow, figures_dir / "cohort_flow_nhanes.png",
                          "NHANES external-validation cohort — participant flow")

    return manifest
