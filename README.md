# An Intelligent Machine Learning-Based Framework for Network Traffic Anomaly Detection

**M.Tech Final-Year Project**  
**Author / Presenter:** Himanshu Rawat  
**Primary Specification:** `Network_Traffic_Anomaly_Detection_Viva_Presentation.pptx`

> **Academic & Operational Note:** This framework provides **detection support and evaluation** to flag unusual network traffic patterns for analyst investigation. Model predictions and alerts do **not** automatically confirm a real cyberattack or replace a human network/security analyst.

---

## Project Status

- **Part 1 – Dataset Collection and Preprocessing:** Completed and verified on the official CICIDS2017 dataset (`2,830,743` raw rows -> `2,519,262` cleaned rows; `X_train=2,015,409 x 69`, `X_test=503,853 x 69`, `X_train_balanced=680,070 x 69`; zero train/test overlap).
- **Part 2 – Machine Learning Implementation:** Planned (Decision Tree, Random Forest, SVM, Logistic Regression).
- **Part 3 – Backend and Frontend Development:** Planned (Flask REST API + HTML/CSS/JS cybersecurity dashboard).
- **Part 4 – Integration, Testing and Final Documentation:** Planned.

---

## Folder Structure

```text
Network-Traffic-Anomaly-Detection/
├── dataset/
│   ├── raw/                  # Place extracted official CICIDS2017 CSV files here
│   └── processed/            # Cleaned dataset, train/test splits, balanced train set, artifacts
├── notebooks/                # Reserved for exploratory notebooks
├── src/
│   ├── config.py             # Project paths, CICIDS2017 schema constants, split defaults
│   ├── utils/
│   │   └── logger.py         # Console + file logging utility
│   ├── data/
│   │   ├── dataset_loader.py     # CSV discovery, encoding fallback, header/column deduplication
│   │   └── dataset_validator.py  # Raw data audit, label normalization, suitability verification
│   ├── preprocessing/
│   │   ├── cleaner.py            # Inf/NaN removal, invalid flow filtering, deduplication, encoding
│   │   ├── imbalance_handler.py  # Train-only class weights & stratified balanced subset builder
│   │   └── pipeline.py           # End-to-end leakage-free Part 1 orchestrator & reporting
│   ├── visualization/
│   │   └── eda_plots.py          # Matplotlib/Seaborn dataset analysis charts
│   ├── models/               # Reserved for Part 2
│   └── evaluation/           # Reserved for Part 2
├── backend/                  # Reserved for Part 3 (Flask API)
├── frontend/                 # Reserved for Part 3 (HTML5/CSS3/JS dashboard)
├── saved_models/             # Reserved for Part 2 trained Joblib models
├── results/
│   ├── figures/              # Generated EDA figures (Part 1) and evaluation charts (Part 2)
│   └── reports/              # Markdown and JSON audit/preprocessing reports
├── scripts/
│   └── run_part1_preprocessing.py  # CLI entrypoint for Part 1
├── documentation/
│   ├── DEVELOPMENT_PROGRESS.md
│   ├── METHODOLOGY_DECISIONS.md
│   └── REFERENCES.md
├── tests/
│   └── test_part1_pipeline.py
├── logs/
├── requirements.txt
└── README.md
```

---

## Setup & Dependencies (Part 1)

Verified in local Python `3.9.6` virtual environment (`.venv`):

- `numpy==2.0.2`
- `pandas==2.3.3`
- `scikit-learn==1.6.1`
- `scipy==1.13.1`
- `joblib==1.5.3`
- `matplotlib==3.9.4`
- `seaborn==0.13.2`

*(Flask will be added in Part 3 to keep dependencies minimal per development phase.)*

### Environment Activation

```bash
git clone https://github.com/notfound07/Network-Traffic-Anomaly-Detection.git
cd Network-Traffic-Anomaly-Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Obtaining the Official CICIDS2017 Dataset

The Canadian Institute for Cybersecurity (CIC) at the University of New Brunswick (UNB) provides `MachineLearningCSV.zip` through its academic registration portal:

1. Open the official dataset portal: https://www.unb.ca/cic/datasets/ids-2017.html
2. Follow the **Download this dataset** link to the official access form: http://cicresearch.ca/CICDataset/CIC-IDS-2017/
3. Submit your details and download **`MachineLearningCSV.zip`**.
4. Extract all 8 CSV files into `dataset/raw/` (either directly or inside `dataset/raw/MachineLearningCVE/`):
   - `Monday-WorkingHours.pcap_ISCX.csv`
   - `Tuesday-WorkingHours.pcap_ISCX.csv`
   - `Wednesday-workingHours.pcap_ISCX.csv`
   - `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`
   - `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv`
   - `Friday-WorkingHours-Morning.pcap_ISCX.csv`
   - `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
   - `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`

Example extraction command after moving `MachineLearningCSV.zip` into `dataset/raw/`:

```bash
unzip dataset/raw/MachineLearningCSV.zip -d dataset/raw/
```

---

## Exact Commands to Verify and Run Part 1

1. **Run the Part 1 automated unit & integration tests:**

```bash
.venv/bin/python -m unittest discover -s tests -v
```

2. **Check whether raw CICIDS2017 CSV files are detected:**

```bash
.venv/bin/python scripts/run_part1_preprocessing.py --check-only
```

3. **Run the full Part 1 preprocessing pipeline (after placing CSVs in `dataset/raw/`):**

```bash
.venv/bin/python scripts/run_part1_preprocessing.py
```

Optional cap for creating the balanced training subset (helpful on 8 GB RAM for SVM in Part 2):

```bash
.venv/bin/python scripts/run_part1_preprocessing.py --balanced-max-per-class 100000
```

4. **Generated Outputs (Verified on Official CICIDS2017 Dataset):**
   - `dataset/processed/cleaned_cicids2017.csv.gz` (`2,519,262` rows)
   - `dataset/processed/X_train.csv.gz`, `y_train.csv.gz` (`2,015,409` rows x `69` features)
   - `dataset/processed/X_test.csv.gz`, `y_test.csv.gz` (`503,853` rows x `69` features)
   - `dataset/processed/y_train_multiclass.csv.gz`, `y_test_multiclass.csv.gz` (`15` categories)
   - `dataset/processed/X_train_balanced.csv.gz`, `y_train_balanced.csv.gz` (`680,070` rows: `340,035` Normal / `340,035` Anomalous)
   - `dataset/processed/multiclass_label_encoder.joblib`, `train_standard_scaler.joblib`, `preprocessing_metadata.json`
   - `results/figures/01_binary_class_distribution.png` through `05_train_test_balance_comparison.png`
   - `results/reports/part1_preprocessing_report.md` and `part1_audit_summary.json`

---

## Part 1 Exploratory Visualisations

Full numeric breakdown is documented in [results/reports/part1_preprocessing_report.md](results/reports/part1_preprocessing_report.md).

| Binary Distribution (Raw vs. Cleaned) | Traffic Categories (Log Scale) |
| :---: | :---: |
| ![Binary Distribution](results/figures/01_binary_class_distribution.png) | ![Attack Categories](results/figures/02_attack_type_distribution.png) |

| Data Quality Audit | Leakage-Free Split & Balancing |
| :---: | :---: |
| ![Quality Audit](results/figures/03_data_quality_audit.png) | ![Split Comparison](results/figures/05_train_test_balance_comparison.png) |
