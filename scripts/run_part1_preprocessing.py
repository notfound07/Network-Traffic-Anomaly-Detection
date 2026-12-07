#!/usr/bin/env python3
"""CLI entrypoint for Part 1: CICIDS2017 validation, cleaning, and splitting."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct execution via `python scripts/run_part1_preprocessing.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    RESULTS_FIGURES_DIR,
    RESULTS_REPORTS_DIR,
)
from src.data.dataset_loader import DatasetNotFoundError, discover_csv_files
from src.preprocessing.pipeline import run_part1_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Part 1 preprocessing."""
    parser = argparse.ArgumentParser(
        description="Run Part 1 dataset inspection, cleaning, and leakage-free splitting."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATASET_RAW_DIR,
        help="Directory containing raw CICIDS2017 CSV files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DATASET_PROCESSED_DIR,
        help="Output directory for cleaned and split datasets.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=RESULTS_FIGURES_DIR,
        help="Output directory for dataset analysis graphs.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=RESULTS_REPORTS_DIR,
        help="Output directory for preprocessing summary reports.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of cleaned dataset reserved for test split (default: 0.20).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for reproducible splitting and balancing (default: 42).",
    )
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional row limit per raw CSV file for quick diagnostics.",
    )
    parser.add_argument(
        "--balanced-max-per-class",
        type=int,
        default=None,
        help="Optional per-class cap when creating X_train_balanced.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip Matplotlib/Seaborn chart generation.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Check whether raw CICIDS2017 CSV files exist without running preprocessing.",
    )
    return parser.parse_args()


def main() -> int:
    """Execute Part 1 CLI workflow and return process exit code."""
    args = parse_args()

    try:
        csv_files, coverage = discover_csv_files(args.raw_dir)
    except DatasetNotFoundError as exc:
        logger.error("%s", exc)
        print(f"\n[ERROR] {exc}\n", file=sys.stderr)
        return 1

    if args.check_only:
        print(
            f"Found {len(csv_files)} CSV file(s) in {args.raw_dir}. "
            f"Official 8-file coverage complete={coverage['is_complete_official_set']}."
        )
        if coverage["missing_official_files"]:
            print(f"Missing official files: {coverage['missing_official_files']}")
        return 0

    try:
        summary = run_part1_pipeline(
            raw_dir=args.raw_dir,
            processed_dir=args.processed_dir,
            figures_dir=args.figures_dir,
            reports_dir=args.reports_dir,
            test_size=args.test_size,
            random_state=args.random_state,
            max_rows_per_file=args.max_rows_per_file,
            balanced_max_per_class=args.balanced_max_per_class,
            generate_plots=not args.no_plots,
        )
    except Exception as exc:
        logger.exception("Part 1 preprocessing pipeline failed: %s", exc)
        print(f"\n[ERROR] Part 1 preprocessing failed: {exc}\n", file=sys.stderr)
        return 1

    print("\nPart 1 preprocessing completed successfully.")
    print(f"Suitability verdict: {summary['suitability']['summary']}")
    print(f"Cleaned dataset rows: {summary['cleaning_report']['final_rows']:,}")
    print(
        f"Train rows: {summary['split_summary']['train_rows']:,} | "
        f"Test rows: {summary['split_summary']['test_rows']:,} | "
        f"Features: {summary['split_summary']['final_feature_count']}"
    )
    print(f"Report written to: {summary['saved_artifacts']['preprocessing_report_md']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
