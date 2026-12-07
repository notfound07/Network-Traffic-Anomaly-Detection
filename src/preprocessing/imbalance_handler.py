"""Class-imbalance measurement and leakage-free training-set resampling."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.config import BINARY_CLASS_NAMES, DEFAULT_RANDOM_STATE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def summarize_binary_balance(y: pd.Series) -> Dict[str, Any]:
    """Summarize class counts, percentages, and majority/minority ratio for binary labels."""
    total = int(len(y))
    counts = y.value_counts().to_dict()
    normal_cnt = int(counts.get(0, 0))
    anomalous_cnt = int(counts.get(1, 0))

    ratio = (
        round(max(normal_cnt, anomalous_cnt) / min(normal_cnt, anomalous_cnt), 4)
        if normal_cnt > 0 and anomalous_cnt > 0
        else None
    )
    return {
        "total": total,
        "Normal": {
            "label": 0,
            "name": BINARY_CLASS_NAMES[0],
            "count": normal_cnt,
            "percentage": round((normal_cnt / total) * 100.0, 4) if total else 0.0,
        },
        "Anomalous": {
            "label": 1,
            "name": BINARY_CLASS_NAMES[1],
            "count": anomalous_cnt,
            "percentage": round((anomalous_cnt / total) * 100.0, 4) if total else 0.0,
        },
        "imbalance_ratio": ratio,
    }


def compute_training_class_weights(y_train: pd.Series) -> Dict[int, float]:
    """Compute Scikit-learn balanced class weights strictly from the training split.

    Args:
        y_train: Binary training labels (0 or 1).

    Returns:
        Dictionary mapping class integer to balanced inverse-frequency weight.
    """
    classes = np.sort(y_train.unique())
    if len(classes) < 2:
        raise ValueError("Cannot compute class weights: fewer than 2 classes in y_train.")
    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train.to_numpy(),
    )
    weight_map = {int(cls): round(float(w), 6) for cls, w in zip(classes, weights)}
    logger.info("Computed train-only balanced class weights: %s", weight_map)
    return weight_map


def _stratified_cap_indices(
    indices: np.ndarray,
    strata: Optional[pd.Series],
    target_size: int,
    random_state: int,
) -> np.ndarray:
    """Downsample ``indices`` to ``target_size`` preserving rare subgroup proportions."""
    if len(indices) <= target_size:
        return indices

    if strata is not None:
        sub_strata = strata.loc[indices]
        counts = sub_strata.value_counts()
        remaining = len(indices) - target_size
        if (
            len(counts) > 1
            and int(counts.min()) >= 2
            and target_size >= len(counts)
            and remaining >= len(counts)
        ):
            sampled_idx, _ = train_test_split(
                indices,
                train_size=target_size,
                stratify=sub_strata,
                random_state=random_state,
            )
            return np.sort(sampled_idx)

    rng = np.random.default_rng(random_state)
    sampled_idx = rng.choice(indices, size=target_size, replace=False)
    return np.sort(sampled_idx)


def create_balanced_training_subset(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    y_train_multiclass: Optional[pd.Series] = None,
    max_samples_per_class: Optional[int] = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, Any]]:
    """Build a 1:1 balanced training subset strictly from ``X_train`` and ``y_train``.

    Never touches ``X_test`` or ``y_test``. Preserves multi-class attack proportions
    within the anomalous class whenever downsampling is applied.

    Args:
        X_train: Training feature DataFrame.
        y_train: Binary training target Series (0=Normal, 1=Anomalous).
        y_train_multiclass: Optional multi-class attack category Series aligned with ``X_train``.
        max_samples_per_class: Optional per-class cap (useful for computationally heavy
            algorithms like RBF-kernel SVM on large datasets). If ``None``, matches the
            minority class size without discarding minority records.
        random_state: Random seed for reproducible sampling.

    Returns:
        Tuple of ``(X_train_balanced, y_train_balanced, balancing_report)``.
    """
    normal_idx = y_train.index[y_train == 0].to_numpy()
    anomalous_idx = y_train.index[y_train == 1].to_numpy()

    if len(normal_idx) == 0 or len(anomalous_idx) == 0:
        raise ValueError("Both Normal (0) and Anomalous (1) samples are required to balance.")

    minority_count = min(len(normal_idx), len(anomalous_idx))
    target_per_class = (
        min(minority_count, int(max_samples_per_class))
        if max_samples_per_class is not None
        else minority_count
    )

    sampled_normal = _stratified_cap_indices(
        normal_idx,
        strata=None,
        target_size=target_per_class,
        random_state=random_state,
    )
    sampled_anomalous = _stratified_cap_indices(
        anomalous_idx,
        strata=y_train_multiclass,
        target_size=target_per_class,
        random_state=random_state,
    )

    combined_idx = np.concatenate([sampled_normal, sampled_anomalous])
    rng = np.random.default_rng(random_state)
    rng.shuffle(combined_idx)

    X_bal = X_train.loc[combined_idx].reset_index(drop=True)
    y_bal = y_train.loc[combined_idx].reset_index(drop=True)

    report: Dict[str, Any] = {
        "strategy": "stratified_undersample_to_balanced",
        "max_samples_per_class": max_samples_per_class,
        "target_samples_per_class": int(target_per_class),
        "before": summarize_binary_balance(y_train),
        "after": summarize_binary_balance(y_bal),
    }
    logger.info(
        "Created train-only balanced subset | per_class=%d | total=%d",
        target_per_class,
        len(y_bal),
    )
    return X_bal, y_bal, report
