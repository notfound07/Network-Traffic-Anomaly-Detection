# Part 1: CICIDS2017 Dataset Audit and Preprocessing Report

- **Generated (UTC):** 2026-12-07T14:31:49.954536+00:00
- **Raw Dataset Directory:** `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/raw`
- **Suitability Verdict:** **SUITABLE: Dataset satisfies all project requirements after cleaning and imbalance handling.**

## 1. Dataset Suitability Verification

| Check | Passed | Observed Detail |
| --- | :---: | --- |
| Labelled traffic records present | Yes | Label column present=True, labelled_rows=2830743 |
| Both Normal and Anomalous classes present | Yes | Normal=2273097, Anomalous=557646 |
| Adequate sample volume (>= 1000 rows) | Yes | Observed rows=2830743 |
| Relevant flow/packet feature count (>= 10 features) | Yes | Observed features=77 |

**Suitability Warnings:**
- Contains 1358 missing and 4376 infinite values requiring cleaning.
- Contains 308381 exact duplicate rows (10.894%) requiring deduplication prior to splitting.
- Significant binary class imbalance detected (ratio=4.0762:1); requires stratified splitting and training-only imbalance handling.

## 2. Raw Dataset Inspection

- **Raw Shape:** 2,830,743 rows x 78 columns (77 features + `Label`)
- **In-Memory Footprint:** 1833.93 MB
- **Missing (`NaN`) Cells:** 1,358
- **Infinite (`±inf`) Cells:** 4,376
- **Exact Duplicate Rows:** 308,381 (10.894%)
- **Binary Imbalance Ratio (Raw):** 4.0762:1

### Raw Class Distribution

| Traffic Category | Count | Percentage (%) |
| --- | ---: | ---: |
| BENIGN | 2,273,097 | 80.3004% |
| DoS Hulk | 231,073 | 8.1630% |
| PortScan | 158,930 | 5.6144% |
| DDoS | 128,027 | 4.5227% |
| DoS GoldenEye | 10,293 | 0.3636% |
| FTP-Patator | 7,938 | 0.2804% |
| SSH-Patator | 5,897 | 0.2083% |
| DoS slowloris | 5,796 | 0.2048% |
| DoS Slowhttptest | 5,499 | 0.1943% |
| Bot | 1,966 | 0.0695% |
| Web Attack - Brute Force | 1,507 | 0.0532% |
| Web Attack - XSS | 652 | 0.0230% |
| Infiltration | 36 | 0.0013% |
| Web Attack - Sql Injection | 21 | 0.0007% |
| Heartbleed | 11 | 0.0004% |

## 3. Data Cleaning Summary

- **Initial Rows:** 2,830,743
- **Cleaned Rows:** 2,519,262 (88.9965% retained)
- **Rows with Missing/Infinite Values Dropped:** 2,867
- **Rows with Negative Flow Duration/Rates/Headers Dropped:** 150
- **Exact Duplicate Rows Dropped:** 307,070
- **Ambiguous Conflicting Feature-Label Rows Dropped:** 1,394
- **Zero-Variance Columns Removed (Fit on Train Only):** 8 (['Bwd PSH Flags', 'Bwd URG Flags', 'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate', 'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate'])

## 4. Leakage-Free Train/Test Split & Imbalance Handling

- **Stratification Strategy:** `multiclass_attack_category` (test size = 20.0%, seed = 42)
- **Training Set (`X_train`):** 2,015,409 rows x 69 features
  - Normal: 1,675,374 (83.13%)
  - Anomalous: 340,035 (16.87%)
- **Testing Set (`X_test` - untouched):** 503,853 rows x 69 features
  - Normal: 418,844 (83.13%)
  - Anomalous: 85,009 (16.87%)
- **Train-Only Balanced Class Weights:** `{0: 0.60148, 1: 2.963532}`
- **Train-Only Balanced Resampled Subset (`X_train_balanced`):** 680,070 rows (Normal=340,035, Anomalous=340,035)

## 5. Saved Artifacts

- `cleaned_dataset`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/cleaned_cicids2017.csv.gz`
- `X_train`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/X_train.csv.gz`
- `y_train`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/y_train.csv.gz`
- `X_test`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/X_test.csv.gz`
- `y_test`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/y_test.csv.gz`
- `y_train_multiclass`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/y_train_multiclass.csv.gz`
- `y_test_multiclass`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/y_test_multiclass.csv.gz`
- `X_train_balanced`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/X_train_balanced.csv.gz`
- `y_train_balanced`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/y_train_balanced.csv.gz`
- `multiclass_label_encoder`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/multiclass_label_encoder.joblib`
- `train_standard_scaler`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/train_standard_scaler.joblib`
- `audit_json`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/reports/part1_audit_summary.json`
- `preprocessing_report_md`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/reports/part1_preprocessing_report.md`
- `preprocessing_metadata_json`: `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/dataset/processed/preprocessing_metadata.json`

## 6. Generated Exploratory Visualisations

- `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/figures/01_binary_class_distribution.png`
- `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/figures/02_attack_type_distribution.png`
- `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/figures/03_data_quality_audit.png`
- `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/figures/04_top_feature_correlations.png`
- `/Users/notfound/Downloads/Network-Traffic-Anomaly-Detection/results/figures/05_train_test_balance_comparison.png`
