"""Dataset discovery and memory-aware CSV ingestion for CICIDS2017."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATASET_RAW_DIR,
    EXPECTED_CICIDS2017_FILES,
    OFFICIAL_CICIDS2017_FORM_URL,
    OFFICIAL_CICIDS2017_PORTAL_URL,
    RAW_LABEL_COLUMN,
)
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DatasetNotFoundError(FileNotFoundError):
    """Raised when expected CICIDS2017 CSV files are missing from the raw directory."""


class DatasetLoadError(RuntimeError):
    """Raised when dataset CSV files cannot be parsed or fail schema checks."""


def discover_csv_files(raw_dir: Path = DATASET_RAW_DIR) -> Tuple[List[Path], Dict[str, Any]]:
    """Discover CSV files recursively inside ``raw_dir`` and check CICIDS2017 coverage.

    Args:
        raw_dir: Root directory where raw CICIDS2017 CSV files are placed.

    Returns:
        Tuple of sorted CSV file paths and a coverage metadata dictionary.

    Raises:
        DatasetNotFoundError: If ``raw_dir`` does not exist or contains no CSV files.
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        raise DatasetNotFoundError(
            f"Raw dataset directory does not exist: {raw_dir}. "
            f"Create it and extract CICIDS2017 MachineLearningCSV.zip inside it."
        )

    csv_files = sorted(
        p for p in raw_dir.rglob("*.csv") if p.is_file() and p.stat().st_size > 0
    )
    zip_files = sorted(p.name for p in raw_dir.rglob("*.zip") if p.is_file())

    if not csv_files:
        zip_hint = (
            f" Found unextracted zip archive(s): {zip_files}. Extract them into {raw_dir} first."
            if zip_files
            else ""
        )
        raise DatasetNotFoundError(
            f"No non-empty CSV files found in {raw_dir}.{zip_hint}\n"
            f"Manual step required:\n"
            f"  1. Visit the official UNB CICIDS2017 page: {OFFICIAL_CICIDS2017_PORTAL_URL}\n"
            f"  2. Complete the dataset access form at: {OFFICIAL_CICIDS2017_FORM_URL}\n"
            f"  3. Download MachineLearningCSV.zip and extract all CSV files into: {raw_dir}"
        )

    discovered_names_lower = {p.name.lower(): p.name for p in csv_files}
    matched_official = [
        name for name in EXPECTED_CICIDS2017_FILES if name.lower() in discovered_names_lower
    ]
    missing_official = [
        name for name in EXPECTED_CICIDS2017_FILES if name.lower() not in discovered_names_lower
    ]
    expected_lower = {name.lower() for name in EXPECTED_CICIDS2017_FILES}
    extra_files = [p.name for p in csv_files if p.name.lower() not in expected_lower]

    if missing_official:
        logger.warning(
            "Missing %d of %d official CICIDS2017 CSV file(s): %s",
            len(missing_official),
            len(EXPECTED_CICIDS2017_FILES),
            missing_official,
        )

    coverage_info: Dict[str, Any] = {
        "raw_dir": str(raw_dir),
        "discovered_files": [str(p) for p in csv_files],
        "discovered_count": len(csv_files),
        "matched_official_files": matched_official,
        "missing_official_files": missing_official,
        "extra_files": extra_files,
        "is_complete_official_set": len(missing_official) == 0,
    }
    return csv_files, coverage_info


def _normalize_headers_and_deduplicate(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """Strip whitespace from headers and drop identical duplicate columns.

    CICIDS2017 CSVs contain leading spaces in column headers and duplicate
    ``Fwd Header Length`` headers (renamed by Pandas to ``Fwd Header Length.1``).
    """
    df = df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    dropped_duplicate_cols: List[str] = []

    # Handle exact duplicate column names if Pandas did not suffix them
    if df.columns.duplicated().any():
        seen: Dict[str, int] = {}
        keep_mask: List[bool] = []
        for idx, col_name in enumerate(df.columns):
            if col_name not in seen:
                seen[col_name] = idx
                keep_mask.append(True)
            else:
                first_col = df.iloc[:, seen[col_name]]
                curr_col = df.iloc[:, idx]
                if first_col.equals(curr_col):
                    keep_mask.append(False)
                    dropped_duplicate_cols.append(col_name)
                else:
                    keep_mask.append(True)
        df = df.iloc[:, keep_mask]

    # Handle Pandas ".1" duplicate suffix (e.g., "Fwd Header Length.1")
    for col_name in list(df.columns):
        if col_name.endswith(".1"):
            base_name = col_name[:-2]
            if base_name in df.columns and df[base_name].equals(df[col_name]):
                df = df.drop(columns=[col_name])
                dropped_duplicate_cols.append(col_name)

    return df, dropped_duplicate_cols


def _downcast_numeric_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64/int64 columns safely to reduce memory footprint."""
    df = df.copy()
    int32_info = np.iinfo(np.int32)

    for col in df.columns:
        if col == RAW_LABEL_COLUMN:
            continue
        dtype = df[col].dtype
        if pd.api.types.is_float_dtype(dtype) and dtype != np.float32:
            df[col] = df[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(dtype) and dtype != np.int32:
            col_min = df[col].min()
            col_max = df[col].max()
            if col_min >= int32_info.min and col_max <= int32_info.max:
                df[col] = df[col].astype(np.int32)

    return df


def load_single_csv(
    file_path: Path,
    max_rows: Optional[int] = None,
    optimize_memory: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load one CICIDS2017 CSV file with encoding fallback and header cleanup.

    Args:
        file_path: Path to the CSV file.
        max_rows: Optional row limit (useful for diagnostics or dry runs).
        optimize_memory: Downcast 64-bit numeric types to 32-bit where lossless.

    Returns:
        Tuple of loaded DataFrame and per-file metadata dictionary.

    Raises:
        DatasetLoadError: If reading fails across supported encodings.
    """
    file_path = Path(file_path)
    if not file_path.is_file():
        raise DatasetLoadError(f"CSV file not found: {file_path}")

    df: Optional[pd.DataFrame] = None
    encoding_used = "utf-8"
    last_error: Optional[Exception] = None

    for encoding in ("utf-8", "cp1252", "latin1"):
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False,
                nrows=max_rows,
            )
            encoding_used = encoding
            break
        except UnicodeDecodeError as exc:
            last_error = exc
            logger.warning(
                "Encoding %s failed for %s (%s); trying fallback encoding.",
                encoding,
                file_path.name,
                exc,
            )
        except Exception as exc:
            raise DatasetLoadError(f"Failed to read CSV file {file_path}: {exc}") from exc

    if df is None:
        raise DatasetLoadError(
            f"Unable to decode CSV file {file_path} with utf-8/cp1252/latin1: {last_error}"
        )

    raw_col_count = len(df.columns)
    df, dropped_duplicate_cols = _normalize_headers_and_deduplicate(df)
    if optimize_memory:
        df = _downcast_numeric_dtypes(df)

    meta: Dict[str, Any] = {
        "file_name": file_path.name,
        "rows": int(len(df)),
        "raw_columns": int(raw_col_count),
        "normalized_columns": int(len(df.columns)),
        "dropped_duplicate_columns": dropped_duplicate_cols,
        "encoding_used": encoding_used,
    }
    logger.info(
        "Loaded %s | rows=%d | cols=%d | encoding=%s | dropped_dup_cols=%s",
        file_path.name,
        meta["rows"],
        meta["normalized_columns"],
        encoding_used,
        dropped_duplicate_cols,
    )
    return df, meta


def load_cicids2017_dataset(
    raw_dir: Path = DATASET_RAW_DIR,
    max_rows_per_file: Optional[int] = None,
    optimize_memory: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Discover, validate schema consistency, and combine CICIDS2017 CSV files.

    Args:
        raw_dir: Directory containing raw CICIDS2017 CSV files.
        max_rows_per_file: Optional per-file row cap for testing/inspection.
        optimize_memory: Whether to downcast numeric columns to 32-bit.

    Returns:
        Combined DataFrame and structured ingestion metadata.

    Raises:
        DatasetNotFoundError: If no CSV files are present in ``raw_dir``.
        DatasetLoadError: If schemas mismatch across CSV files or reading fails.
    """
    csv_files, coverage_info = discover_csv_files(raw_dir)
    frames: List[pd.DataFrame] = []
    file_summaries: List[Dict[str, Any]] = []
    reference_columns: Optional[List[str]] = None

    for csv_path in csv_files:
        df_part, meta = load_single_csv(
            csv_path,
            max_rows=max_rows_per_file,
            optimize_memory=optimize_memory,
        )
        current_cols = list(df_part.columns)
        if reference_columns is None:
            reference_columns = current_cols
        elif current_cols != reference_columns:
            missing_cols = sorted(set(reference_columns) - set(current_cols))
            extra_cols = sorted(set(current_cols) - set(reference_columns))
            raise DatasetLoadError(
                f"Schema mismatch in {csv_path.name}. "
                f"Missing columns={missing_cols}, Extra columns={extra_cols}"
            )
        frames.append(df_part)
        file_summaries.append(meta)

    if not frames:
        raise DatasetLoadError("No data frames were loaded from discovered CSV files.")

    combined_df = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()

    ingestion_metadata: Dict[str, Any] = {
        "coverage": coverage_info,
        "files": file_summaries,
        "combined_rows": int(len(combined_df)),
        "combined_columns": int(len(combined_df.columns)),
        "memory_mb": round(
            float(combined_df.memory_usage(deep=True).sum() / (1024 ** 2)), 2
        ),
    }
    logger.info(
        "Combined %d CSV file(s): total_rows=%d, total_cols=%d, memory=%.2f MB",
        len(file_summaries),
        ingestion_metadata["combined_rows"],
        ingestion_metadata["combined_columns"],
        ingestion_metadata["memory_mb"],
    )
    return combined_df, ingestion_metadata
