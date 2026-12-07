"""Dataset quality auditing, label normalization, and suitability verification."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import (
    KNOWN_SENTINEL_NEGATIVE_COLUMNS,
    MIN_SUITABILITY_FEATURES,
    MIN_SUITABILITY_SAMPLES,
    NON_NEGATIVE_FLOW_COLUMNS,
    NORMAL_CLASS_NAME,
    RAW_LABEL_COLUMN,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


def normalize_label_text(value: Any) -> str:
    """Normalize CICIDS2017 label strings (handling Windows-1252/UTF-8 artifacts).

    Args:
        value: Raw label cell value.

    Returns:
        Cleaned, canonical label string (empty string if missing/NaN).
    """
    if pd.isna(value):
        return ""
    text = str(value).strip()
    # Replace en-dash, em-dash, Windows-1252 0x96, or UTF-8 replacement character
    text = re.sub(r"\s*[\x96\u2013\u2014\ufffd]+\s*", " - ", text)
    # Handle cases where replacement left double spaces after "Web Attack"
    text = re.sub(r"^Web Attack\s{2,}(.+)$", r"Web Attack - \1", text)
    # Collapse excess whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def audit_raw_dataset(
    df: pd.DataFrame,
    ingestion_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Inspect dimensions, missing/infinite/duplicate/negative values, and class balance.

    Args:
        df: Raw combined DataFrame with stripped column headers.
        ingestion_metadata: Optional metadata returned by ``load_cicids2017_dataset``.

    Returns:
        JSON-serializable dictionary summarizing dataset quality and distributions.
    """
    total_rows = int(len(df))
    total_cols = int(len(df.columns))
    has_label = RAW_LABEL_COLUMN in df.columns
    feature_cols = [c for c in df.columns if c != RAW_LABEL_COLUMN]

    missing_by_col: Dict[str, int] = {}
    infinite_by_col: Dict[str, int] = {}
    non_numeric_cols: List[str] = []
    sentinel_negative_cols: Dict[str, int] = {}
    unexpected_negative_cols: Dict[str, int] = {}

    for col in feature_cols:
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            na_count = int(series.isna().sum())
            inf_count = int(np.isinf(series.to_numpy(dtype=np.float64, copy=False)).sum())
            neg_count = int((series < 0).sum())
        else:
            non_numeric_cols.append(col)
            coerced = pd.to_numeric(series, errors="coerce")
            na_count = int(coerced.isna().sum())
            arr = coerced.to_numpy(dtype=np.float64, copy=False)
            inf_count = int(np.isinf(arr).sum())
            neg_count = int((coerced < 0).sum())

        if na_count > 0:
            missing_by_col[col] = na_count
        if inf_count > 0:
            infinite_by_col[col] = inf_count
        if neg_count > 0:
            if col in KNOWN_SENTINEL_NEGATIVE_COLUMNS:
                sentinel_negative_cols[col] = neg_count
            elif col in NON_NEGATIVE_FLOW_COLUMNS:
                unexpected_negative_cols[col] = neg_count
            else:
                unexpected_negative_cols[col] = neg_count

    if has_label:
        label_missing = int(df[RAW_LABEL_COLUMN].isna().sum())
        if label_missing > 0:
            missing_by_col[RAW_LABEL_COLUMN] = label_missing
        normalized_labels = df[RAW_LABEL_COLUMN].map(normalize_label_text)
        raw_unique_labels = sorted(str(x) for x in df[RAW_LABEL_COLUMN].dropna().unique())
        vc = normalized_labels[normalized_labels != ""].value_counts()
        multiclass_distribution: Dict[str, Dict[str, Any]] = {
            str(label): {
                "count": int(cnt),
                "percentage": round((int(cnt) / total_rows) * 100.0, 4) if total_rows else 0.0,
            }
            for label, cnt in vc.items()
        }
        normal_count = int(vc.get(NORMAL_CLASS_NAME, 0))
        anomalous_count = int(vc.sum() - normal_count)
    else:
        raw_unique_labels = []
        multiclass_distribution = {}
        normal_count = 0
        anomalous_count = 0

    duplicate_rows_count = int(df.duplicated().sum())
    memory_mb = round(float(df.memory_usage(deep=True).sum() / (1024 ** 2)), 2)

    valid_labeled = normal_count + anomalous_count
    binary_distribution: Dict[str, Dict[str, Any]] = {
        "Normal": {
            "count": normal_count,
            "percentage": round((normal_count / valid_labeled) * 100.0, 4)
            if valid_labeled
            else 0.0,
        },
        "Anomalous": {
            "count": anomalous_count,
            "percentage": round((anomalous_count / valid_labeled) * 100.0, 4)
            if valid_labeled
            else 0.0,
        },
    }

    if normal_count > 0 and anomalous_count > 0:
        imbalance_ratio = round(
            max(normal_count, anomalous_count) / min(normal_count, anomalous_count), 4
        )
    else:
        imbalance_ratio = None

    audit: Dict[str, Any] = {
        "ingestion": ingestion_metadata or {},
        "shape": {"rows": total_rows, "columns": total_cols},
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "memory_mb": memory_mb,
        "label_column_present": has_label,
        "raw_unique_labels": raw_unique_labels,
        "missing_values_total": int(sum(missing_by_col.values())),
        "missing_values_by_column": missing_by_col,
        "infinite_values_total": int(sum(infinite_by_col.values())),
        "infinite_values_by_column": infinite_by_col,
        "duplicate_rows_count": duplicate_rows_count,
        "duplicate_rows_percentage": round((duplicate_rows_count / total_rows) * 100.0, 4)
        if total_rows
        else 0.0,
        "non_numeric_feature_columns": non_numeric_cols,
        "sentinel_negative_columns": sentinel_negative_cols,
        "unexpected_negative_columns": unexpected_negative_cols,
        "multiclass_distribution": multiclass_distribution,
        "binary_distribution": binary_distribution,
        "binary_imbalance_ratio": imbalance_ratio,
    }
    logger.info(
        "Raw audit complete | rows=%d | cols=%d | missing=%d | inf=%d | duplicates=%d | normal=%d | anomalous=%d",
        total_rows,
        total_cols,
        audit["missing_values_total"],
        audit["infinite_values_total"],
        duplicate_rows_count,
        normal_count,
        anomalous_count,
    )
    return audit


def verify_dataset_suitability(
    audit: Dict[str, Any],
    min_samples: int = MIN_SUITABILITY_SAMPLES,
    min_features: int = MIN_SUITABILITY_FEATURES,
) -> Dict[str, Any]:
    """Verify whether the inspected dataset satisfies the Viva specification criteria.

    Criteria checked (Presentation Slide 5):
      - Labelled network traffic records
      - Normal and anomalous classes present
      - Relevant flow/packet statistics (numeric feature count)
      - Adequate sample volume for train/test splitting
      - Quantified class imbalance and data quality issues

    Args:
        audit: Output from ``audit_raw_dataset``.
        min_samples: Minimum total rows required for suitability.
        min_features: Minimum flow features required for suitability.

    Returns:
        Dictionary with ``is_suitable``, ``checks``, ``warnings``, and ``summary``.
    """
    rows = int(audit["shape"]["rows"])
    feature_count = int(audit["feature_count"])
    has_label = bool(audit["label_column_present"])
    normal_cnt = int(audit["binary_distribution"]["Normal"]["count"])
    anomalous_cnt = int(audit["binary_distribution"]["Anomalous"]["count"])

    checks: List[Dict[str, Any]] = [
        {
            "criterion": "Labelled traffic records present",
            "passed": has_label and (normal_cnt + anomalous_cnt) > 0,
            "detail": f"Label column present={has_label}, labelled_rows={normal_cnt + anomalous_cnt}",
        },
        {
            "criterion": "Both Normal and Anomalous classes present",
            "passed": normal_cnt > 0 and anomalous_cnt > 0,
            "detail": f"Normal={normal_cnt}, Anomalous={anomalous_cnt}",
        },
        {
            "criterion": f"Adequate sample volume (>= {min_samples} rows)",
            "passed": rows >= min_samples,
            "detail": f"Observed rows={rows}",
        },
        {
            "criterion": f"Relevant flow/packet feature count (>= {min_features} features)",
            "passed": feature_count >= min_features,
            "detail": f"Observed features={feature_count}",
        },
    ]

    warnings: List[str] = []
    if audit["missing_values_total"] > 0 or audit["infinite_values_total"] > 0:
        warnings.append(
            f"Contains {audit['missing_values_total']} missing and "
            f"{audit['infinite_values_total']} infinite values requiring cleaning."
        )
    if audit["duplicate_rows_count"] > 0:
        warnings.append(
            f"Contains {audit['duplicate_rows_count']} exact duplicate rows "
            f"({audit['duplicate_rows_percentage']}%) requiring deduplication prior to splitting."
        )
    imbalance = audit.get("binary_imbalance_ratio")
    if imbalance is not None and imbalance >= 2.0:
        warnings.append(
            f"Significant binary class imbalance detected (ratio={imbalance}:1); "
            f"requires stratified splitting and training-only imbalance handling."
        )

    is_suitable = all(item["passed"] for item in checks)
    summary = (
        "SUITABLE: Dataset satisfies all project requirements after cleaning and imbalance handling."
        if is_suitable
        else "UNSUITABLE: One or more core dataset suitability checks failed."
    )
    logger.info("Dataset suitability verdict: %s", summary)
    return {
        "is_suitable": is_suitable,
        "checks": checks,
        "warnings": warnings,
        "summary": summary,
    }
