"""Unit and integration tests for Part 1 data ingestion, cleaning, and splitting."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_loader import (
    DatasetLoadError,
    DatasetNotFoundError,
    discover_csv_files,
    load_cicids2017_dataset,
)
from src.data.dataset_validator import (
    audit_raw_dataset,
    normalize_label_text,
    verify_dataset_suitability,
)
from src.preprocessing.cleaner import clean_traffic_dataframe
from src.preprocessing.imbalance_handler import create_balanced_training_subset
from src.preprocessing.pipeline import run_part1_pipeline


def _build_synthetic_cicids_csvs(raw_dir: Path, include_cp1252: bool = True) -> None:
    """Create schema-accurate synthetic CICIDS2017 CSV fixtures inside ``raw_dir``."""
    rng = np.random.default_rng(123)
    columns = [
        " Destination Port",
        " Flow Duration",
        " Total Fwd Packets",
        " Fwd Header Length",
        " Fwd Header Length",  # Intentional duplicate header like CICIDS2017
        " Bwd PSH Flags",      # Zero-variance column
        " Flow Bytes/s",
        " Flow Packets/s",
        " Init_Win_bytes_forward",
        " Label",
    ]

    # File 1: Normal + DoS Hulk + invalid rows + duplicates
    rows_f1 = []
    for i in range(180):
        rows_f1.append([
            80 if i % 2 == 0 else 443,
            float(1000 + i * 15),
            int(2 + (i % 8)),
            40 + (i % 5) * 4,
            40 + (i % 5) * 4,
            0,
            float(500.0 + rng.uniform(10.0, 200.0)),
            float(10.0 + rng.uniform(1.0, 20.0)),
            -1 if i % 10 == 0 else 8192,
            "BENIGN",
        ])
    for i in range(40):
        rows_f1.append([
            80,
            float(50000 + i * 100),
            int(10 + (i % 4)),
            80 + i,
            80 + i,
            0,
            float(15000.0 + rng.uniform(100.0, 500.0)),
            float(200.0 + rng.uniform(5.0, 50.0)),
            29200,
            "DoS Hulk",
        ])
    # Exact duplicate row (should be deduplicated)
    rows_f1.append(list(rows_f1[0]))
    # Infinity row (should be dropped)
    rows_f1.append([80, 0.0, 2, 40, 40, 0, "Infinity", np.inf, 8192, "BENIGN"])
    # NaN row (should be dropped)
    rows_f1.append([80, 120.0, 2, 40, 40, 0, np.nan, 12.0, 8192, "BENIGN"])
    # Invalid negative flow duration row (should be dropped)
    rows_f1.append([80, -50.0, 2, 40, 40, 0, 100.0, 10.0, 8192, "BENIGN"])

    csv1_path = raw_dir / "Monday-WorkingHours.pcap_ISCX.csv"
    df1 = pd.DataFrame(rows_f1, columns=columns)
    df1.to_csv(csv1_path, index=False, encoding="utf-8")

    # File 2: Web attack with Windows-1252 0x96 en-dash + PortScan
    rows_f2 = []
    web_label = "Web Attack \u2013 Brute Force" if include_cp1252 else "Web Attack - Brute Force"
    for i in range(25):
        rows_f2.append([
            8080,
            float(3000 + i * 25),
            int(4 + (i % 3)),
            60 + i,
            60 + i,
            0,
            float(2400.0 + i * 10),
            float(40.0 + i),
            65535,
            web_label,
        ])
    for i in range(30):
        rows_f2.append([
            22 + i,
            float(150 + i * 5),
            1,
            20 + (i % 3),
            20 + (i % 3),
            0,
            float(400.0 + i * 3),
            float(80.0 + i),
            1024,
            "PortScan",
        ])

    csv2_path = raw_dir / "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"
    df2 = pd.DataFrame(rows_f2, columns=columns)
    df2.to_csv(
        csv2_path,
        index=False,
        encoding="cp1252" if include_cp1252 else "utf-8",
    )


class TestPart1Pipeline(unittest.TestCase):
    """Verify Part 1 ingestion, validation, cleaning, splitting, and plotting."""

    def test_missing_dataset_raises_actionable_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            with self.assertRaises(DatasetNotFoundError) as ctx:
                discover_csv_files(raw_dir)
            self.assertIn("unb.ca/cic/datasets/ids-2017.html", str(ctx.exception))

            # Unextracted zip hint check
            (raw_dir / "MachineLearningCSV.zip").write_bytes(b"placeholder")
            with self.assertRaises(DatasetNotFoundError) as zip_ctx:
                discover_csv_files(raw_dir)
            self.assertIn("MachineLearningCSV.zip", str(zip_ctx.exception))

    def test_label_normalization_handles_encoding_artifacts(self) -> None:
        self.assertEqual(normalize_label_text(" BENIGN "), "BENIGN")
        self.assertEqual(
            normalize_label_text("Web Attack \x96 Brute Force"),
            "Web Attack - Brute Force",
        )
        self.assertEqual(
            normalize_label_text("Web Attack \ufffd XSS"),
            "Web Attack - XSS",
        )
        self.assertEqual(
            normalize_label_text("Web Attack  Sql Injection"),
            "Web Attack - Sql Injection",
        )

    def test_load_audit_and_cleaning_preserves_sentinels(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            _build_synthetic_cicids_csvs(raw_dir, include_cp1252=True)

            raw_df, meta = load_cicids2017_dataset(raw_dir)
            # Duplicate 'Fwd Header Length.1' column must be dropped automatically
            self.assertEqual(meta["combined_columns"], 9)
            self.assertIn("Fwd Header Length", raw_df.columns)
            self.assertNotIn("Fwd Header Length.1", raw_df.columns)

            audit = audit_raw_dataset(raw_df, ingestion_metadata=meta)
            self.assertEqual(audit["shape"]["rows"], 279)
            self.assertGreater(audit["infinite_values_total"], 0)
            self.assertGreater(audit["missing_values_total"], 0)
            self.assertEqual(audit["duplicate_rows_count"], 1)
            self.assertIn("Init_Win_bytes_forward", audit["sentinel_negative_columns"])
            self.assertIn("Flow Duration", audit["unexpected_negative_columns"])
            self.assertIn("Web Attack - Brute Force", audit["multiclass_distribution"])

            suitability = verify_dataset_suitability(
                audit, min_samples=100, min_features=5
            )
            self.assertTrue(suitability["is_suitable"])

            cleaned_df, clean_report = clean_traffic_dataframe(raw_df)
            # 4 bad rows (1 dup, 1 inf, 1 NaN, 1 negative Flow Duration) removed from 279 -> 275
            self.assertEqual(clean_report["final_rows"], 275)
            # Sentinel -1 in Init_Win_bytes_forward must be preserved
            self.assertTrue((cleaned_df["Init_Win_bytes_forward"] == -1).any())
            # No inf or NaN left
            self.assertEqual(int(cleaned_df.isna().sum().sum()), 0)

    def test_schema_mismatch_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            raw_dir.mkdir()
            pd.DataFrame({"A": [1, 2], "Label": ["BENIGN", "DDoS"]}).to_csv(
                raw_dir / "a.csv", index=False
            )
            pd.DataFrame({"B": [1, 2], "Label": ["BENIGN", "DDoS"]}).to_csv(
                raw_dir / "b.csv", index=False
            )
            with self.assertRaises(DatasetLoadError):
                load_cicids2017_dataset(raw_dir)

    def test_end_to_end_pipeline_leakage_free_and_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            proc_dir = tmp_path / "processed"
            fig_dir = tmp_path / "figures"
            rep_dir = tmp_path / "reports"
            raw_dir.mkdir()
            _build_synthetic_cicids_csvs(raw_dir, include_cp1252=True)

            summary = run_part1_pipeline(
                raw_dir=raw_dir,
                processed_dir=proc_dir,
                figures_dir=fig_dir,
                reports_dir=rep_dir,
                test_size=0.20,
                random_state=42,
                min_suitability_samples=100,
                min_suitability_features=5,
                generate_plots=True,
            )

            # Verify expected artifacts exist
            for artifact_path in summary["saved_artifacts"].values():
                self.assertTrue(Path(artifact_path).is_file(), f"Missing {artifact_path}")
                self.assertGreater(Path(artifact_path).stat().st_size, 0)

            self.assertEqual(len(summary["generated_figures"]), 5)
            for fig_path in summary["generated_figures"]:
                self.assertTrue(Path(fig_path).is_file(), f"Missing figure {fig_path}")
                self.assertGreater(Path(fig_path).stat().st_size, 0)

            # Verify zero-variance column removed ONLY via X_train inspection
            self.assertIn(
                "Bwd PSH Flags",
                summary["split_summary"]["zero_variance_columns_removed"],
            )

            X_train = pd.read_csv(proc_dir / "X_train.csv.gz", compression="gzip")
            X_test = pd.read_csv(proc_dir / "X_test.csv.gz", compression="gzip")
            y_train = pd.read_csv(proc_dir / "y_train.csv.gz", compression="gzip")["binary_label"]
            y_test = pd.read_csv(proc_dir / "y_test.csv.gz", compression="gzip")["binary_label"]
            X_bal = pd.read_csv(proc_dir / "X_train_balanced.csv.gz", compression="gzip")
            y_bal = pd.read_csv(proc_dir / "y_train_balanced.csv.gz", compression="gzip")["binary_label"]

            self.assertNotIn("Bwd PSH Flags", X_train.columns)
            self.assertNotIn("Bwd PSH Flags", X_test.columns)
            self.assertEqual(len(X_train) + len(X_test), 275)

            # Verify zero exact-row leakage between X_train and X_test
            train_tuples = set(map(tuple, X_train.round(4).to_numpy()))
            test_tuples = set(map(tuple, X_test.round(4).to_numpy()))
            self.assertEqual(len(train_tuples.intersection(test_tuples)), 0)

            # Verify StandardScaler was fit on X_train ONLY (not full dataset)
            scaler = joblib.load(proc_dir / "train_standard_scaler.joblib")
            np.testing.assert_allclose(
                scaler.mean_, X_train.mean().to_numpy(), rtol=1e-4, atol=1e-4
            )

            # Verify X_train_balanced is 1:1 balanced and strictly derived from X_train
            self.assertEqual(int((y_bal == 0).sum()), int((y_bal == 1).sum()))
            bal_tuples = set(map(tuple, X_bal.round(4).to_numpy()))
            self.assertTrue(bal_tuples.issubset(train_tuples))
            self.assertEqual(len(bal_tuples.intersection(test_tuples)), 0)

            # Verify X_test retained natural imbalanced class proportions
            self.assertGreater(int((y_test == 0).sum()), int((y_test == 1).sum()))
            self.assertGreater(int((y_train == 0).sum()), int((y_train == 1).sum()))

            # Verify JSON and MD reports parse cleanly
            parsed_json = json.loads((rep_dir / "part1_audit_summary.json").read_text())
            self.assertTrue(parsed_json["suitability"]["is_suitable"])

    def test_imbalance_handler_respects_cap(self) -> None:
        X = pd.DataFrame({"f1": np.arange(100, dtype=np.float32), "f2": np.arange(100, dtype=np.float32)})
        y = pd.Series([0] * 80 + [1] * 20, dtype=np.int32)
        y_multi = pd.Series(["BENIGN"] * 80 + ["DDoS"] * 10 + ["PortScan"] * 10)
        X_bal, y_bal, report = create_balanced_training_subset(
            X, y, y_train_multiclass=y_multi, max_samples_per_class=10, random_state=42
        )
        self.assertEqual(len(X_bal), 20)
        self.assertEqual(int((y_bal == 0).sum()), 10)
        self.assertEqual(int((y_bal == 1).sum()), 10)
        self.assertEqual(report["after"]["total"], 20)

    def test_cleaning_removes_conflicting_labels_and_negative_headers_keeps_iat_jitter(self) -> None:
        df = pd.DataFrame(
            {
                "Flow Duration": [100.0, 100.0, 200.0, 300.0],
                "Flow Bytes/s": [50.0, 50.0, 60.0, 70.0],
                "Flow Packets/s": [2.0, 2.0, 3.0, 4.0],
                "Fwd Header Length": [40, 40, -32212234632, 40],
                "Flow IAT Min": [10, 10, 5, -14],
                "Label": ["BENIGN", "PortScan", "BENIGN", "Heartbleed"],
            }
        )
        cleaned, report = clean_traffic_dataframe(df)
        self.assertEqual(report["dropped_negative_flow_rows"], 1)
        self.assertEqual(report["dropped_conflicting_label_rows"], 2)
        self.assertEqual(report["final_rows"], 1)
        self.assertEqual(cleaned.iloc[0]["Label"], "Heartbleed")
        self.assertEqual(cleaned.iloc[0]["Flow IAT Min"], -14)

    def test_cli_script_handles_missing_dataset_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "run_part1_preprocessing.py"),
                    "--raw-dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("Manual step required", proc.stderr)


if __name__ == "__main__":
    unittest.main()
