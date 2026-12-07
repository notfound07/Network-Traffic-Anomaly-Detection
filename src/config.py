"""Project configuration constants and CICIDS2017 schema specifications."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, FrozenSet, Tuple

# Workspace directory layout
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATASET_RAW_DIR: Path = PROJECT_ROOT / "dataset" / "raw"
DATASET_PROCESSED_DIR: Path = PROJECT_ROOT / "dataset" / "processed"
RESULTS_FIGURES_DIR: Path = PROJECT_ROOT / "results" / "figures"
RESULTS_REPORTS_DIR: Path = PROJECT_ROOT / "results" / "reports"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Official CICIDS2017 MachineLearningCSV archive files
OFFICIAL_CICIDS2017_PORTAL_URL: str = "https://www.unb.ca/cic/datasets/ids-2017.html"
OFFICIAL_CICIDS2017_FORM_URL: str = "http://cicresearch.ca/CICDataset/CIC-IDS-2017/"

EXPECTED_CICIDS2017_FILES: Tuple[str, ...] = (
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
)

# Column and target conventions
RAW_LABEL_COLUMN: str = "Label"
NORMAL_CLASS_NAME: str = "BENIGN"
BINARY_TARGET_COLUMN: str = "binary_label"
MULTICLASS_TARGET_COLUMN: str = "attack_category"
MULTICLASS_ENCODED_COLUMN: str = "attack_category_encoded"
BINARY_CLASS_NAMES: Dict[int, str] = {0: "Normal", 1: "Anomalous"}

# CICFlowMeter columns where -1 is a documented sentinel for absent TCP window/info
# rather than a corrupted negative rate/duration measurement.
KNOWN_SENTINEL_NEGATIVE_COLUMNS: FrozenSet[str] = frozenset(
    {
        "Init_Win_bytes_forward",
        "Init_Win_bytes_backward",
    }
)

# Flow duration, rate, and packet/header length columns that cannot physically be negative.
# Note: Flow IAT Min is intentionally excluded because small negative microsecond jitter
# (down to -14 us) occurs in valid attack traces including 4 of 11 Heartbleed flows.
NON_NEGATIVE_FLOW_COLUMNS: Tuple[str, ...] = (
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Header Length",
    "Bwd Header Length",
    "min_seg_size_forward",
)

# Reproducibility and splitting defaults
DEFAULT_RANDOM_STATE: int = 42
DEFAULT_TEST_SIZE: float = 0.20
DEFAULT_BALANCED_MAX_PER_CLASS: int = 100_000
MIN_SUITABILITY_SAMPLES: int = 1_000
MIN_SUITABILITY_FEATURES: int = 10
