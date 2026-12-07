"""Stateless cleaning, numeric coercion, deduplication, and target encoding."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from src.config import (
    BINARY_TARGET_COLUMN,
    MULTICLASS_ENCODED_COLUMN,
    MULTICLASS_TARGET_COLUMN,
    NON_NEGATIVE_FLOW_COLUMNS,
    NORMAL_CLASS_NAME,
    RAW_LABEL_COLUMN,
)
from src.data.dataset_validator import normalize_label_text
from src.utils.logger import get_logger

logger = get_logger(__name__)


def clean_traffic_dataframe(
    df: pd.DataFrame,
    drop_negative_flow_metrics: bool = True,
    drop_duplicates: bool = True,
    drop_conflicting_feature_labels: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean raw CICIDS2017 traffic records using strictly row-independent rules.

    Cleaning steps performed before train/test splitting (except deduplication,
    which prevents identical rows from leaking across splits):
      1. Validate and normalize the target ``Label`` column; drop empty labels.
      2. Coerce feature columns to numeric and convert ``+inf`` / ``-inf`` to ``NaN``.
      3. Drop rows containing ``NaN`` feature values.
      4. Optionally remove physically invalid negative flow durations or rates
         (while preserving ``Init_Win_bytes_* == -1`` CICFlowMeter sentinels).
      5. Optionally remove exact duplicate rows to eliminate train/test leakage.

    Args:
        df: Raw DataFrame with stripped column names.
        drop_negative_flow_metrics: Remove rows with negative duration/byte-rate/packet-rate.
        drop_duplicates: Remove exact duplicate records across all columns.

    Returns:
        Tuple of cleaned DataFrame and structured cleaning report dictionary.

    Raises:
        ValueError: If ``Label`` column is missing or no valid rows remain.
    """
    if RAW_LABEL_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{RAW_LABEL_COLUMN}' not found in DataFrame.")

    cleaned = df.copy()
    initial_rows = int(len(cleaned))
    feature_cols = [c for c in cleaned.columns if c != RAW_LABEL_COLUMN]

    # 1. Normalize target label strings and drop missing/empty labels
    cleaned[RAW_LABEL_COLUMN] = cleaned[RAW_LABEL_COLUMN].map(normalize_label_text)
    empty_label_mask = cleaned[RAW_LABEL_COLUMN] == ""
    dropped_empty_labels = int(empty_label_mask.sum())
    if dropped_empty_labels > 0:
        cleaned = cleaned.loc[~empty_label_mask].copy()

    # 2. Numeric coercion and +/-inf replacement with NaN
    coerced_non_numeric_cols: List[str] = []
    inf_values_replaced = 0
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(cleaned[col]):
            coerced_non_numeric_cols.append(col)
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        col_arr = cleaned[col].to_numpy(dtype=np.float64, copy=False)
        inf_mask = np.isinf(col_arr)
        col_inf_cnt = int(inf_mask.sum())
        if col_inf_cnt > 0:
            inf_values_replaced += col_inf_cnt
            cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)

    # 3. Drop rows containing NaN values (including converted infinities)
    before_na_drop = int(len(cleaned))
    cleaned = cleaned.dropna(axis=0, how="any")
    dropped_na_or_inf_rows = before_na_drop - int(len(cleaned))

    # 4. Drop invalid negative flow duration / flow rates (if present)
    dropped_negative_flow_rows = 0
    if drop_negative_flow_metrics:
        neg_mask = pd.Series(False, index=cleaned.index)
        for col in NON_NEGATIVE_FLOW_COLUMNS:
            if col in cleaned.columns:
                neg_mask = neg_mask | (cleaned[col] < 0)
        dropped_negative_flow_rows = int(neg_mask.sum())
        if dropped_negative_flow_rows > 0:
            cleaned = cleaned.loc[~neg_mask]

    # 5. Drop exact duplicates to avoid identical records in both train and test splits
    dropped_duplicate_rows = 0
    if drop_duplicates:
        before_dup = int(len(cleaned))
        cleaned = cleaned.drop_duplicates()
        dropped_duplicate_rows = before_dup - int(len(cleaned))

    # 6. Drop feature-identical rows with conflicting labels to eliminate ambiguity
    #    and prevent identical feature vectors from spanning train and test splits.
    dropped_conflicting_label_rows = 0
    if drop_conflicting_feature_labels:
        conflict_mask = cleaned.duplicated(subset=feature_cols, keep=False)
        dropped_conflicting_label_rows = int(conflict_mask.sum())
        if dropped_conflicting_label_rows > 0:
            cleaned = cleaned.loc[~conflict_mask]

    cleaned = cleaned.reset_index(drop=True)
    final_rows = int(len(cleaned))

    if final_rows == 0:
        raise ValueError("All rows were removed during cleaning; cannot continue preprocessing.")

    report: Dict[str, Any] = {
        "initial_rows": initial_rows,
        "final_rows": final_rows,
        "total_rows_removed": initial_rows - final_rows,
        "retention_percentage": round((final_rows / initial_rows) * 100.0, 4) if initial_rows else 0.0,
        "dropped_empty_label_rows": dropped_empty_labels,
        "coerced_non_numeric_columns": coerced_non_numeric_cols,
        "infinite_cells_converted_to_nan": inf_values_replaced,
        "dropped_nan_or_inf_rows": dropped_na_or_inf_rows,
        "dropped_negative_flow_rows": dropped_negative_flow_rows,
        "dropped_duplicate_rows": dropped_duplicate_rows,
        "dropped_conflicting_label_rows": dropped_conflicting_label_rows,
    }
    logger.info(
        "Cleaning complete | initial=%d | final=%d | removed=%d (%.2f%% retained)",
        initial_rows,
        final_rows,
        report["total_rows_removed"],
        report["retention_percentage"],
    )
    return cleaned, report


def add_binary_and_multiclass_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create canonical binary (0=Normal, 1=Anomalous) and text attack-category columns.

    Args:
        df: Cleaned DataFrame containing normalized ``Label`` column.

    Returns:
        DataFrame copy with ``attack_category`` and ``binary_label`` columns.
    """
    if RAW_LABEL_COLUMN not in df.columns:
        raise ValueError(f"Expected column '{RAW_LABEL_COLUMN}' is missing.")

    labeled = df.copy()
    labeled[MULTICLASS_TARGET_COLUMN] = labeled[RAW_LABEL_COLUMN].map(normalize_label_text)
    labeled[BINARY_TARGET_COLUMN] = np.where(
        labeled[MULTICLASS_TARGET_COLUMN] == NORMAL_CLASS_NAME, 0, 1
    ).astype(np.int32)
    return labeled


def fit_multiclass_encoder(
    y_train_categories: pd.Series,
) -> Tuple[LabelEncoder, Dict[str, int]]:
    """Fit ``LabelEncoder`` strictly on training multi-class labels to prevent leakage.

    Args:
        y_train_categories: Training series of normalized attack-category strings.

    Returns:
        Fitted ``LabelEncoder`` and mapping dictionary ``{label_name: encoded_id}``.
    """
    encoder = LabelEncoder()
    encoder.fit(y_train_categories.astype(str))
    mapping = {str(cls): int(idx) for idx, cls in enumerate(encoder.classes_)}
    logger.info("Fitted multiclass LabelEncoder on %d classes from training split.", len(mapping))
    return encoder, mapping


def encode_multiclass_series(
    series: pd.Series,
    encoder: LabelEncoder,
) -> pd.Series:
    """Transform normalized attack-category strings using a train-fitted ``LabelEncoder``."""
    encoded = encoder.transform(series.astype(str))
    return pd.Series(encoded.astype(np.int32), index=series.index, name=MULTICLASS_ENCODED_COLUMN)
