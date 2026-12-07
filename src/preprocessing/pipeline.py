"""End-to-end leakage-free Part 1 preprocessing pipeline and report generator."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    BINARY_TARGET_COLUMN,
    DATASET_PROCESSED_DIR,
    DATASET_RAW_DIR,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    MIN_SUITABILITY_FEATURES,
    MIN_SUITABILITY_SAMPLES,
    MULTICLASS_ENCODED_COLUMN,
    MULTICLASS_TARGET_COLUMN,
    RAW_LABEL_COLUMN,
    RESULTS_FIGURES_DIR,
    RESULTS_REPORTS_DIR,
)
from src.data.dataset_loader import load_cicids2017_dataset
from src.data.dataset_validator import audit_raw_dataset, verify_dataset_suitability
from src.preprocessing.cleaner import (
    add_binary_and_multiclass_labels,
    clean_traffic_dataframe,
    encode_multiclass_series,
    fit_multiclass_encoder,
)
from src.preprocessing.imbalance_handler import (
    compute_training_class_weights,
    create_balanced_training_subset,
    summarize_binary_balance,
)
from src.utils.logger import get_logger
from src.visualization.eda_plots import generate_part1_eda_plots

logger = get_logger(__name__)


def _identify_zero_variance_columns(X_train: pd.DataFrame) -> List[str]:
    """Identify zero-variance constant features strictly from ``X_train``."""
    zero_var_cols: List[str] = []
    for col in X_train.columns:
        if X_train[col].nunique(dropna=False) <= 1:
            zero_var_cols.append(str(col))
    return zero_var_cols


def _split_without_leakage(
    X: pd.DataFrame,
    y_binary: pd.Series,
    y_multiclass: pd.Series,
    test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series, str]:
    """Perform stratified train/test splitting without exposing test records to training."""
    vc = y_multiclass.value_counts()
    min_class_count = int(vc.min()) if len(vc) > 0 else 0
    # Need enough samples in every subgroup so both train and test get >= 1 sample
    min_needed_for_stratify = max(2, int(np.ceil(1.0 / min(test_size, 1.0 - test_size))))

    if len(vc) > 1 and min_class_count >= min_needed_for_stratify:
        stratify_target = y_multiclass
        stratify_mode = "multiclass_attack_category"
    else:
        stratify_target = y_binary
        stratify_mode = "binary_label"
        logger.warning(
            "Falling back to binary stratification because rarest attack class has only %d row(s).",
            min_class_count,
        )

    X_train, X_test, y_train, y_test, y_train_multi, y_test_multi = train_test_split(
        X,
        y_binary,
        y_multiclass,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target,
    )

    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        y_train_multi.reset_index(drop=True),
        y_test_multi.reset_index(drop=True),
        stratify_mode,
    )


def _write_markdown_report(summary: Dict[str, Any], report_path: Path) -> None:
    """Write an academic-grade Part 1 preprocessing report using measured values."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    raw = summary["raw_audit"]
    suit = summary["suitability"]
    clean = summary["cleaning_report"]
    split = summary["split_summary"]
    bal = summary["balancing_report"]

    lines: List[str] = [
        "# Part 1: CICIDS2017 Dataset Audit and Preprocessing Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        f"- **Raw Dataset Directory:** `{raw.get('ingestion', {}).get('coverage', {}).get('raw_dir', 'N/A')}`",
        f"- **Suitability Verdict:** **{suit['summary']}**",
        "",
        "## 1. Dataset Suitability Verification",
        "",
        "| Check | Passed | Observed Detail |",
        "| --- | :---: | --- |",
    ]
    for chk in suit["checks"]:
        lines.append(
            f"| {chk['criterion']} | {'Yes' if chk['passed'] else 'No'} | {chk['detail']} |"
        )
    if suit["warnings"]:
        lines.extend(["", "**Suitability Warnings:**"])
        for w in suit["warnings"]:
            lines.append(f"- {w}")

    lines.extend(
        [
            "",
            "## 2. Raw Dataset Inspection",
            "",
            f"- **Raw Shape:** {raw['shape']['rows']:,} rows x {raw['shape']['columns']} columns ({raw['feature_count']} features + `Label`)",
            f"- **In-Memory Footprint:** {raw['memory_mb']} MB",
            f"- **Missing (`NaN`) Cells:** {raw['missing_values_total']:,}",
            f"- **Infinite (`±inf`) Cells:** {raw['infinite_values_total']:,}",
            f"- **Exact Duplicate Rows:** {raw['duplicate_rows_count']:,} ({raw['duplicate_rows_percentage']}%)",
            f"- **Binary Imbalance Ratio (Raw):** {raw['binary_imbalance_ratio']}:1",
            "",
            "### Raw Class Distribution",
            "",
            "| Traffic Category | Count | Percentage (%) |",
            "| --- | ---: | ---: |",
        ]
    )
    for label_name, stats in raw["multiclass_distribution"].items():
        lines.append(f"| {label_name} | {stats['count']:,} | {stats['percentage']:.4f}% |")

    lines.extend(
        [
            "",
            "## 3. Data Cleaning Summary",
            "",
            f"- **Initial Rows:** {clean['initial_rows']:,}",
            f"- **Cleaned Rows:** {clean['final_rows']:,} ({clean['retention_percentage']:.4f}% retained)",
            f"- **Rows with Missing/Infinite Values Dropped:** {clean['dropped_nan_or_inf_rows']:,}",
            f"- **Rows with Negative Flow Duration/Rates/Headers Dropped:** {clean['dropped_negative_flow_rows']:,}",
            f"- **Exact Duplicate Rows Dropped:** {clean['dropped_duplicate_rows']:,}",
            f"- **Ambiguous Conflicting Feature-Label Rows Dropped:** {clean.get('dropped_conflicting_label_rows', 0):,}",
            f"- **Zero-Variance Columns Removed (Fit on Train Only):** {len(split['zero_variance_columns_removed'])} ({split['zero_variance_columns_removed']})",
            "",
            "## 4. Leakage-Free Train/Test Split & Imbalance Handling",
            "",
            f"- **Stratification Strategy:** `{split['stratification_mode']}` (test size = {split['test_size'] * 100:.1f}%, seed = {split['random_state']})",
            f"- **Training Set (`X_train`):** {split['train_rows']:,} rows x {split['final_feature_count']} features",
            f"  - Normal: {split['train_balance']['Normal']['count']:,} ({split['train_balance']['Normal']['percentage']:.2f}%)",
            f"  - Anomalous: {split['train_balance']['Anomalous']['count']:,} ({split['train_balance']['Anomalous']['percentage']:.2f}%)",
            f"- **Testing Set (`X_test` - untouched):** {split['test_rows']:,} rows x {split['final_feature_count']} features",
            f"  - Normal: {split['test_balance']['Normal']['count']:,} ({split['test_balance']['Normal']['percentage']:.2f}%)",
            f"  - Anomalous: {split['test_balance']['Anomalous']['count']:,} ({split['test_balance']['Anomalous']['percentage']:.2f}%)",
            f"- **Train-Only Balanced Class Weights:** `{summary['train_class_weights']}`",
            f"- **Train-Only Balanced Resampled Subset (`X_train_balanced`):** {bal['after']['total']:,} rows "
            f"(Normal={bal['after']['Normal']['count']:,}, Anomalous={bal['after']['Anomalous']['count']:,})",
            "",
            "## 5. Saved Artifacts",
            "",
        ]
    )
    for key, path_str in summary["saved_artifacts"].items():
        lines.append(f"- `{key}`: `{path_str}`")

    if summary.get("generated_figures"):
        lines.extend(["", "## 6. Generated Exploratory Visualisations", ""])
        for fig_path in summary["generated_figures"]:
            lines.append(f"- `{fig_path}`")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote Part 1 Markdown report to %s", report_path)


def run_part1_pipeline(
    raw_dir: Path = DATASET_RAW_DIR,
    processed_dir: Path = DATASET_PROCESSED_DIR,
    figures_dir: Path = RESULTS_FIGURES_DIR,
    reports_dir: Path = RESULTS_REPORTS_DIR,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    max_rows_per_file: Optional[int] = None,
    balanced_max_per_class: Optional[int] = None,
    min_suitability_samples: int = MIN_SUITABILITY_SAMPLES,
    min_suitability_features: int = MIN_SUITABILITY_FEATURES,
    generate_plots: bool = True,
) -> Dict[str, Any]:
    """Execute the complete Part 1 ingestion, validation, cleaning, and splitting pipeline.

    Args:
        raw_dir: Directory containing raw CICIDS2017 CSV files.
        processed_dir: Output directory for cleaned and split datasets.
        figures_dir: Output directory for EDA charts.
        reports_dir: Output directory for Markdown and JSON reports.
        test_size: Fraction of cleaned records reserved for testing.
        random_state: Seed for reproducible splitting and sampling.
        max_rows_per_file: Optional per-file row cap (for diagnostics/dry runs).
        balanced_max_per_class: Optional per-class cap for ``X_train_balanced``.
        min_suitability_samples: Minimum row count for suitability check.
        min_suitability_features: Minimum feature count for suitability check.
        generate_plots: Whether to render and save EDA visualisations.

    Returns:
        Structured JSON-serializable summary of all Part 1 metrics and outputs.
    """
    processed_dir = Path(processed_dir)
    figures_dir = Path(figures_dir)
    reports_dir = Path(reports_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load raw CSV files (preserving exact float64 precision before deduplication)
    raw_df, ingestion_meta = load_cicids2017_dataset(
        raw_dir=raw_dir,
        max_rows_per_file=max_rows_per_file,
        optimize_memory=False,
    )

    # 2. Inspect raw dimensions, quality, class distribution, and suitability
    raw_audit = audit_raw_dataset(raw_df, ingestion_metadata=ingestion_meta)
    suitability = verify_dataset_suitability(
        raw_audit,
        min_samples=min_suitability_samples,
        min_features=min_suitability_features,
    )
    if not suitability["is_suitable"]:
        raise ValueError(f"Dataset failed suitability checks: {suitability['summary']}")

    # 3. Clean data and encode deterministic binary/normalized category labels
    cleaned_df, cleaning_report = clean_traffic_dataframe(raw_df)
    del raw_df
    gc.collect()

    labeled_df = add_binary_and_multiclass_labels(cleaned_df)
    del cleaned_df
    gc.collect()

    feature_cols = [
        c
        for c in labeled_df.columns
        if c not in {RAW_LABEL_COLUMN, MULTICLASS_TARGET_COLUMN, BINARY_TARGET_COLUMN}
    ]

    # Save cleaned complete dataset (with canonical normalized labels)
    cleaned_path = processed_dir / "cleaned_cicids2017.csv.gz"
    labeled_df.to_csv(cleaned_path, index=False, compression="gzip")
    logger.info("Saved cleaned dataset to %s", cleaned_path)

    # 4. Separate features and targets
    X = labeled_df[feature_cols].copy()
    y_binary = labeled_df[BINARY_TARGET_COLUMN].copy()
    y_multiclass = labeled_df[MULTICLASS_TARGET_COLUMN].copy()
    del labeled_df
    gc.collect()

    # 5. Leakage-free stratified split
    (
        X_train,
        X_test,
        y_train,
        y_test,
        y_train_multi,
        y_test_multi,
        stratify_mode,
    ) = _split_without_leakage(
        X,
        y_binary,
        y_multiclass,
        test_size=test_size,
        random_state=random_state,
    )
    del X, y_binary, y_multiclass
    gc.collect()

    # 6. Train-only zero-variance column removal & label/scaler fitting (zero leakage)
    zero_var_cols = _identify_zero_variance_columns(X_train)
    if zero_var_cols:
        X_train = X_train.drop(columns=zero_var_cols)
        X_test = X_test.drop(columns=zero_var_cols)
        logger.info("Removed %d zero-variance columns identified on X_train: %s", len(zero_var_cols), zero_var_cols)

    final_features = list(X_train.columns)
    label_encoder, multiclass_mapping = fit_multiclass_encoder(y_train_multi)

    # Handle edge case if stratify fell back to binary on small subset and test has unseen label
    known_classes = set(label_encoder.classes_)
    unseen_test_labels = set(y_test_multi.unique()) - known_classes
    if unseen_test_labels:
        logger.warning(
            "Test split contains labels unseen in train due to small sample size: %s",
            sorted(unseen_test_labels),
        )
        y_train_multi_enc = encode_multiclass_series(y_train_multi, label_encoder)
        y_test_multi_enc = y_test_multi.map(lambda lbl: multiclass_mapping.get(str(lbl), -1)).astype(np.int32)
    else:
        y_train_multi_enc = encode_multiclass_series(y_train_multi, label_encoder)
        y_test_multi_enc = encode_multiclass_series(y_test_multi, label_encoder)

    # Fit StandardScaler strictly on X_train for linear/SVM models in Part 2
    train_scaler = StandardScaler()
    train_scaler.fit(X_train)

    # 7. Train-only class imbalance handling
    train_class_weights = compute_training_class_weights(y_train)
    X_train_bal, y_train_bal, balancing_report = create_balanced_training_subset(
        X_train,
        y_train,
        y_train_multiclass=y_train_multi,
        max_samples_per_class=balanced_max_per_class,
        random_state=random_state,
    )

    # 8. Save split datasets & preprocessing artifacts
    x_train_path = processed_dir / "X_train.csv.gz"
    y_train_path = processed_dir / "y_train.csv.gz"
    x_test_path = processed_dir / "X_test.csv.gz"
    y_test_path = processed_dir / "y_test.csv.gz"
    y_train_multi_path = processed_dir / "y_train_multiclass.csv.gz"
    y_test_multi_path = processed_dir / "y_test_multiclass.csv.gz"
    x_train_bal_path = processed_dir / "X_train_balanced.csv.gz"
    y_train_bal_path = processed_dir / "y_train_balanced.csv.gz"
    encoder_path = processed_dir / "multiclass_label_encoder.joblib"
    scaler_path = processed_dir / "train_standard_scaler.joblib"

    X_train.to_csv(x_train_path, index=False, compression="gzip")
    y_train.to_frame(name=BINARY_TARGET_COLUMN).to_csv(y_train_path, index=False, compression="gzip")
    X_test.to_csv(x_test_path, index=False, compression="gzip")
    y_test.to_frame(name=BINARY_TARGET_COLUMN).to_csv(y_test_path, index=False, compression="gzip")

    pd.DataFrame(
        {
            MULTICLASS_TARGET_COLUMN: y_train_multi,
            MULTICLASS_ENCODED_COLUMN: y_train_multi_enc,
        }
    ).to_csv(y_train_multi_path, index=False, compression="gzip")
    pd.DataFrame(
        {
            MULTICLASS_TARGET_COLUMN: y_test_multi,
            MULTICLASS_ENCODED_COLUMN: y_test_multi_enc,
        }
    ).to_csv(y_test_multi_path, index=False, compression="gzip")

    X_train_bal.to_csv(x_train_bal_path, index=False, compression="gzip")
    y_train_bal.to_frame(name=BINARY_TARGET_COLUMN).to_csv(y_train_bal_path, index=False, compression="gzip")

    joblib.dump(label_encoder, encoder_path)
    joblib.dump(train_scaler, scaler_path)

    split_summary: Dict[str, Any] = {
        "test_size": test_size,
        "random_state": random_state,
        "stratification_mode": stratify_mode,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "final_feature_count": len(final_features),
        "final_features": final_features,
        "zero_variance_columns_removed": zero_var_cols,
        "train_balance": summarize_binary_balance(y_train),
        "test_balance": summarize_binary_balance(y_test),
        "multiclass_encoding_map": multiclass_mapping,
    }

    saved_artifacts = {
        "cleaned_dataset": str(cleaned_path),
        "X_train": str(x_train_path),
        "y_train": str(y_train_path),
        "X_test": str(x_test_path),
        "y_test": str(y_test_path),
        "y_train_multiclass": str(y_train_multi_path),
        "y_test_multiclass": str(y_test_multi_path),
        "X_train_balanced": str(x_train_bal_path),
        "y_train_balanced": str(y_train_bal_path),
        "multiclass_label_encoder": str(encoder_path),
        "train_standard_scaler": str(scaler_path),
    }

    # 9. Generate EDA visualisations
    generated_figures: List[str] = []
    if generate_plots:
        generated_figures = generate_part1_eda_plots(
            raw_audit=raw_audit,
            cleaning_report=cleaning_report,
            split_summary=split_summary,
            balancing_report=balancing_report,
            X_train=X_train,
            y_train=y_train,
            figures_dir=figures_dir,
        )

    # 10. Save reports and metadata
    audit_json_path = reports_dir / "part1_audit_summary.json"
    report_md_path = reports_dir / "part1_preprocessing_report.md"
    metadata_json_path = processed_dir / "preprocessing_metadata.json"

    saved_artifacts["audit_json"] = str(audit_json_path)
    saved_artifacts["preprocessing_report_md"] = str(report_md_path)
    saved_artifacts["preprocessing_metadata_json"] = str(metadata_json_path)

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_audit": raw_audit,
        "suitability": suitability,
        "cleaning_report": cleaning_report,
        "split_summary": split_summary,
        "train_class_weights": train_class_weights,
        "balancing_report": balancing_report,
        "generated_figures": generated_figures,
        "saved_artifacts": saved_artifacts,
    }

    audit_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    metadata_json_path.write_text(
        json.dumps(
            {
                "final_features": final_features,
                "zero_variance_columns_removed": zero_var_cols,
                "multiclass_encoding_map": multiclass_mapping,
                "train_class_weights": train_class_weights,
                "split_summary": {
                    k: v for k, v in split_summary.items() if k != "final_features"
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_markdown_report(summary, report_md_path)

    logger.info("Part 1 preprocessing pipeline completed successfully.")
    return summary
