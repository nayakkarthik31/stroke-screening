"""Command-line entry point for the stroke screening pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
REPORTS_DIR = REPO_ROOT / "reports"

log = logging.getLogger("stroke")


def _cmd_download(args: argparse.Namespace) -> int:
    from stroke.data import download

    download.run(
        years=args.years,
        output_dir=DATA_DIR / "raw",
        nhanes_cycles=args.nhanes_cycles,
        skip_nhanes=args.skip_nhanes,
        skip_brfss=args.skip_brfss,
    )
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    from stroke.data import ingest_brfss, ingest_nhanes

    variables_yaml = CONFIG_DIR / "variables.yaml"
    ingest_brfss.run(raw_dir=DATA_DIR / "raw", out_dir=DATA_DIR / "interim", variables_yaml=variables_yaml)
    ingest_nhanes.run(raw_dir=DATA_DIR / "raw", out_dir=DATA_DIR / "interim", variables_yaml=variables_yaml)
    return 0


def _cmd_cohort(args: argparse.Namespace) -> int:
    from stroke.data import cohort

    cohort.run(
        interim_dir=DATA_DIR / "interim",
        out_dir=DATA_DIR / "processed",
        config_path=CONFIG_DIR / "cohort.yaml",
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from stroke.models import train

    if args.sweep:
        train.run_sweep(
            processed_dir=DATA_DIR / "processed",
            config_dir=CONFIG_DIR,
            tiers=args.tiers,
            strategies=args.strategies,
            models=args.models,
            n_iter=args.n_iter,
            sample_n=args.sample_n,
        )
    else:
        train.run(
            processed_dir=DATA_DIR / "processed",
            config_dir=CONFIG_DIR,
            tier=args.tier,
            strategy=args.strategy,
            model=args.model,
            n_iter=args.n_iter,
            sample_n=args.sample_n,
        )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from stroke.evaluation import metrics, plots, subgroup

    metrics.run(
        processed_dir=DATA_DIR / "processed",
        out_dir=REPORTS_DIR / "tables",
        n_bootstrap=args.n_bootstrap,
        sample_n=args.sample_n,
    )
    metrics.run_external(
        processed_dir=DATA_DIR / "processed",
        out_dir=REPORTS_DIR / "tables",
        n_bootstrap=args.n_bootstrap,
    )
    subgroup.run(
        processed_dir=DATA_DIR / "processed",
        out_dir=REPORTS_DIR / "tables",
    )
    if not args.skip_figures:
        plots.emit_phase7_figures(
            processed_dir=DATA_DIR / "processed",
            out_dir=REPORTS_DIR / "figures",
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from stroke.interpret import shap_runner, simplified_score

    shap_runner.run(
        processed_dir=DATA_DIR / "processed",
        out_dir=REPORTS_DIR / "figures",
    )
    simplified_score.run(
        processed_dir=DATA_DIR / "processed",
        out_dir=REPORTS_DIR,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stroke", description=__doc__)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    pd = sub.add_parser("download", help="Download BRFSS and NHANES raw files from CDC")
    pd.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023],
                    help="BRFSS annual cycles to fetch")
    pd.add_argument("--nhanes-cycles", nargs="+", choices=["L", "P"], default=None,
                    help="NHANES cycle codes (default: both L and P)")
    pd.add_argument("--skip-nhanes", action="store_true")
    pd.add_argument("--skip-brfss", action="store_true")
    pd.set_defaults(func=_cmd_download)

    pi = sub.add_parser("ingest", help="Parse raw XPT files into harmonized parquet")
    pi.set_defaults(func=_cmd_ingest)

    pc = sub.add_parser("cohort", help="Apply inclusion/exclusion rules and build splits")
    pc.set_defaults(func=_cmd_cohort)

    pt = sub.add_parser("train", help="Train one model or run the full sweep")
    pt.add_argument("--tier", choices=["lowcost", "labs"], default="lowcost")
    pt.add_argument(
        "--strategy",
        choices=["none", "class_weight_balanced", "smote_nc", "threshold_tune"],
        default="none",
    )
    pt.add_argument(
        "--model",
        choices=["logistic_regression", "random_forest", "xgboost"],
        default="logistic_regression",
    )
    pt.add_argument("--n-iter", type=int, default=None,
                    help="RandomizedSearchCV iterations (default: from models.yaml)")
    pt.add_argument("--sample-n", type=int, default=None,
                    help="subsample train.parquet to this many rows (for smoke runs)")
    pt.add_argument("--sweep", action="store_true",
                    help="run the full grid: --tiers x --models x --strategies")
    pt.add_argument("--tiers", nargs="+", default=None)
    pt.add_argument("--models", nargs="+", default=None)
    pt.add_argument("--strategies", nargs="+", default=None)
    pt.set_defaults(func=_cmd_train)

    pe = sub.add_parser("evaluate", help="Compute metrics on held-out test sets + NHANES external + subgroup")
    pe.add_argument("--n-bootstrap", type=int, default=200,
                    help="bootstrap resamples for confidence intervals (default 200)")
    pe.add_argument("--skip-figures", action="store_true",
                    help="skip ROC/PR/calibration figure emission")
    pe.add_argument("--sample-n", type=int, default=None,
                    help="subsample the held-out test set (e.g. 50000) to speed bootstrap CIs")
    pe.set_defaults(func=_cmd_evaluate)

    pr = sub.add_parser("report", help="Generate SHAP figures and the simplified score card")
    pr.set_defaults(func=_cmd_report)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
