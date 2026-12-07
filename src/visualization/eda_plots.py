"""Exploratory data analysis visualization generators for Part 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_RANDOM_STATE
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Clean academic styling
sns.set_theme(style="whitegrid", context="notebook")


def _save_figure(fig: plt.Figure, out_path: Path) -> str:
    """Save figure safely with tight layout and close handle to free memory."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved EDA figure: %s", out_path)
    return str(out_path)


def plot_binary_distribution(
    raw_audit: Dict[str, Any],
    split_summary: Dict[str, Any],
    out_path: Path,
) -> str:
    """Plot Normal vs Anomalous traffic counts before and after cleaning."""
    raw_bin = raw_audit["binary_distribution"]
    train_bin = split_summary["train_balance"]
    test_bin = split_summary["test_balance"]

    cleaned_normal = train_bin["Normal"]["count"] + test_bin["Normal"]["count"]
    cleaned_anom = train_bin["Anomalous"]["count"] + test_bin["Anomalous"]["count"]

    categories = ["Normal (BENIGN)", "Anomalous (Attack)"]
    raw_counts = [raw_bin["Normal"]["count"], raw_bin["Anomalous"]["count"]]
    clean_counts = [cleaned_normal, cleaned_anom]

    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_raw = ax.bar(x - width / 2, raw_counts, width, label="Raw Dataset", color="#4C78A8")
    bars_clean = ax.bar(x + width / 2, clean_counts, width, label="Cleaned Dataset", color="#F58518")

    ax.set_title("Binary Traffic Class Distribution (Raw vs Cleaned)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Network Flow Records")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.legend()

    for bars in (bars_raw, bars_clean):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h):,}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    return _save_figure(fig, out_path)


def plot_multiclass_distribution(raw_audit: Dict[str, Any], out_path: Path) -> str:
    """Plot horizontal bar chart of raw CICIDS2017 traffic categories."""
    dist = raw_audit.get("multiclass_distribution", {})
    if not dist:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No class distribution data available", ha="center", va="center")
        return _save_figure(fig, out_path)

    labels = list(dist.keys())
    counts = [dist[lbl]["count"] for lbl in labels]
    order = np.argsort(counts)
    labels_sorted = [labels[i] for i in order]
    counts_sorted = [counts[i] for i in order]

    colors = ["#2CA02C" if lbl == "BENIGN" else "#D62728" for lbl in labels_sorted]

    fig_height = max(5.0, 0.42 * len(labels_sorted) + 1.5)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    bars = ax.barh(labels_sorted, counts_sorted, color=colors, alpha=0.88)

    use_log = max(counts_sorted) / max(1, min(counts_sorted)) > 50
    if use_log:
        ax.set_xscale("log")
        ax.set_xlabel("Record Count (log scale)")
    else:
        ax.set_xlabel("Record Count")

    ax.set_title("CICIDS2017 Traffic Category Distribution (Raw)", fontsize=13, fontweight="bold")
    for lbl, bar, cnt in zip(labels_sorted, bars, counts_sorted):
        pct = dist[lbl]["percentage"]
        ax.annotate(
            f" {cnt:,} ({pct:.2f}%)",
            xy=(bar.get_width(), bar.get_y() + bar.get_height() / 2),
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax.set_xlim(right=max(counts_sorted) * (5.0 if use_log else 1.25))
    return _save_figure(fig, out_path)


def plot_data_quality_audit(cleaning_report: Dict[str, Any], out_path: Path) -> str:
    """Plot breakdown of rows removed vs retained during Part 1 cleaning."""
    labels = [
        "Retained Clean Rows",
        "Duplicate Rows Removed",
        "NaN / Inf Rows Removed",
        "Conflicting Feature-Label Removed",
        "Negative Flow/Header Removed",
        "Empty Label Rows Removed",
    ]
    values = [
        cleaning_report["final_rows"],
        cleaning_report["dropped_duplicate_rows"],
        cleaning_report["dropped_nan_or_inf_rows"],
        cleaning_report.get("dropped_conflicting_label_rows", 0),
        cleaning_report["dropped_negative_flow_rows"],
        cleaning_report["dropped_empty_label_rows"],
    ]
    colors = ["#2CA02C", "#FF7F0E", "#D62728", "#E377C2", "#9467BD", "#8C564B"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1])
    ax.set_title("Data Quality Cleaning Breakdown", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Flow Records")

    max_val = max(values) if values else 1
    for bar in bars:
        w = bar.get_width()
        ax.annotate(
            f" {int(w):,}",
            xy=(w, bar.get_y() + bar.get_height() / 2),
            va="center",
            ha="left",
            fontsize=9,
        )
    ax.set_xlim(right=max(1, max_val) * 1.18)
    return _save_figure(fig, out_path)


def plot_train_correlation_heatmap(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    out_path: Path,
    top_k: int = 15,
    max_eval_rows: int = 200_000,
) -> str:
    """Plot correlation heatmap for top features correlated with binary label on X_train only."""
    if len(X_train) > max_eval_rows:
        X_sample, _, y_sample, _ = train_test_split(
            X_train,
            y_train,
            train_size=max_eval_rows,
            stratify=y_train,
            random_state=DEFAULT_RANDOM_STATE,
        )
        sample_note = f"Stratified train sample n={max_eval_rows:,}"
    else:
        X_sample = X_train
        y_sample = y_train
        sample_note = f"Full training split n={len(X_train):,}"

    corrs = X_sample.corrwith(y_sample).abs().dropna().sort_values(ascending=False)
    selected_cols = list(corrs.head(top_k).index)
    if not selected_cols:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.text(0.5, 0.5, "Insufficient variance for correlation plot", ha="center", va="center")
        return _save_figure(fig, out_path)

    corr_df = X_sample[selected_cols].copy()
    corr_df["binary_label"] = y_sample.to_numpy()
    corr_matrix = corr_df.corr()

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        corr_matrix,
        cmap="coolwarm",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title(
        f"Top {len(selected_cols)} Flow Features Correlation Matrix (Train Only; {sample_note})",
        fontsize=12,
        fontweight="bold",
    )
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    return _save_figure(fig, out_path)


def plot_split_and_balance_comparison(
    split_summary: Dict[str, Any],
    balancing_report: Dict[str, Any],
    out_path: Path,
) -> str:
    """Visualize stratified train/test distribution and train-only balanced subset."""
    train_bal = split_summary["train_balance"]
    test_bal = split_summary["test_balance"]
    resampled = balancing_report["after"]

    groups = ["X_train (Natural)", "X_test (Untouched)", "X_train_balanced"]
    normal_counts = [
        train_bal["Normal"]["count"],
        test_bal["Normal"]["count"],
        resampled["Normal"]["count"],
    ]
    anom_counts = [
        train_bal["Anomalous"]["count"],
        test_bal["Anomalous"]["count"],
        resampled["Anomalous"]["count"],
    ]

    x = np.arange(len(groups))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    b1 = ax.bar(x - width / 2, normal_counts, width, label="Normal (0)", color="#1F77B4")
    b2 = ax.bar(x + width / 2, anom_counts, width, label="Anomalous (1)", color="#D62728")

    ax.set_title("Leakage-Free Split and Train-Only Balancing Comparison", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Flow Records")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h):,}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    return _save_figure(fig, out_path)


def generate_part1_eda_plots(
    raw_audit: Dict[str, Any],
    cleaning_report: Dict[str, Any],
    split_summary: Dict[str, Any],
    balancing_report: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    figures_dir: Path,
) -> List[str]:
    """Generate and save all Part 1 dataset analysis visualisations."""
    figures_dir = Path(figures_dir)
    saved_paths: List[str] = [
        plot_binary_distribution(
            raw_audit, split_summary, figures_dir / "01_binary_class_distribution.png"
        ),
        plot_multiclass_distribution(
            raw_audit, figures_dir / "02_attack_type_distribution.png"
        ),
        plot_data_quality_audit(
            cleaning_report, figures_dir / "03_data_quality_audit.png"
        ),
        plot_train_correlation_heatmap(
            X_train, y_train, figures_dir / "04_top_feature_correlations.png"
        ),
        plot_split_and_balance_comparison(
            split_summary, balancing_report, figures_dir / "05_train_test_balance_comparison.png"
        ),
    ]
    return saved_paths
