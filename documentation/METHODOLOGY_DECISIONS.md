# Methodology and Implementation Decisions Record

This document records original architectural and methodological choices made during development for academic traceability and M.Tech thesis/viva defense.

---

## 1. Part 1 Preprocessing Decisions

### 1.1 Header Cleanup and Duplicate Column Handling
- **Observation:** Official CICIDS2017 CSV files (`MachineLearningCSV.zip`) contain leading whitespace in header names (e.g., `' Destination Port'`, `' Label'`) and duplicate header `'Fwd Header Length'` (parsed by Pandas as `'Fwd Header Length'` and `'Fwd Header Length.1'`) [Citation needed: Sharafaldin et al., 2018; Engelen et al., 2021].
- **Decision:** Strip whitespace across all column headers and automatically verify and drop identical `.1` duplicate columns (`dataset_loader._normalize_headers_and_deduplicate`).
- **Rationale:** Ensures uniform feature schemas across CSV files and eliminates redundant collinear columns without manual hardcoding.

### 1.2 Character Encoding Normalization in Attack Labels
- **Observation:** The Thursday Web Attacks CSV (`Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`) includes Windows-1252 `0x96` (en-dash) characters inside labels such as `Web Attack – Brute Force` [Citation needed: Engelen et al., 2021].
- **Decision:** Attempt `utf-8` first, then fall back cleanly to `cp1252` / `latin1`, and normalize non-ASCII dash artifacts (`\x96`, `\u2013`, `\u2014`, `\ufffd`) into standard ASCII `' - '` separators (`dataset_validator.normalize_label_text`).
- **Rationale:** Prevents `UnicodeDecodeError` crashes and avoids fragmented label categories during stratification and encoding.

### 1.3 Handling Infinite, Missing, Negative, and Conflicting-Label Values
- **Observation:** Inspection of the real CICIDS2017 CSVs revealed:
  - `1,358` `NaN` cells in `Flow Bytes/s` and `4,376` `±inf` cells across `Flow Bytes/s` (`1,509`) and `Flow Packets/s` (`2,867`) [Citation needed: Engelen et al., 2021].
  - `115` `BENIGN` rows with negative `Flow Duration` / `Flow Bytes/s` / `Flow Packets/s` (down to `-13` µs).
  - `35` `BENIGN` rows with 32-bit signed integer wraparound in `Fwd Header Length` (`min=-32,212,234,632`), `Bwd Header Length` (`min=-1,073,741,320`), and `min_seg_size_forward` (`min=-536,870,661`).
  - `2,891` rows with small negative `Flow IAT Min` (`min=-14` µs), including `4` of the `11` total `Heartbleed` records.
  - `-1` sentinel values in `Init_Win_bytes_forward` (`1,001,189` rows) and `Init_Win_bytes_backward` (`1,441,552` rows) when TCP window metadata is absent.
  - `1,394` cleaned rows (`697` pairs) with 100% identical 77 flow features but conflicting `BENIGN` vs. attack labels (`PortScan`: `564`, `DoS Hulk`: `129`, `DDoS`: `3`, `DoS slowloris`: `1`).
- **Decision:**
  - Convert `±inf` to `NaN` and drop all `2,867` rows with `NaN`/`±inf` rate features rather than fabricating zero-duration byte rates.
  - Remove the `150` rows with negative `Flow Duration`, `Flow Bytes/s`, `Flow Packets/s`, `Fwd Header Length`, `Bwd Header Length`, or `min_seg_size_forward`.
  - **Preserve** `-1` in `Init_Win_bytes_*` and small negative `Flow IAT Min` jitter so non-TCP flows and `Heartbleed` traces are not discarded.
  - Drop all `1,394` ambiguous feature-identical conflicting-label rows (`0.055%` of deduplicated rows).
- **Rationale:** Protects real network protocol semantics, prevents impossible negative byte/duration counts, eliminates label contradiction, and guarantees zero identical feature vectors span `X_train` and `X_test`.

### 1.4 Data Leakage Prevention Protocol
Strict separation is enforced between row-independent operations and dataset-wide statistical operations:
1. **Exact `float64` Precision Before Deduplication & Splitting:** Early testing showed that downcasting `float64` -> `float32` prior to deduplication caused `22,614` distinct rows to collapse as false duplicates (`330,995` vs `308,381` true raw duplicates). Ingestion retains exact `float64` precision through cleaning and splitting.
2. **Exact Duplicate & Conflict Removal Before Split:** Removing `307,070` exact duplicates and `1,394` conflicting feature-label rows prior to `train_test_split` ensures `hash(X_train) ∩ hash(X_test) == ∅` (verified `0` overlap across `2,015,409` train and `503,853` test rows).
3. **Stratified Train/Test Split (80/20):** Stratified by `attack_category` across all `15` traffic categories (`X_train=2,015,409`, `X_test=503,853`).
4. **Train-Only Parameter Fitting:**
   - All `8` zero-variance columns (`Bwd PSH Flags`, `Bwd URG Flags`, `Fwd Avg Bytes/Bulk`, `Fwd Avg Packets/Bulk`, `Fwd Avg Bulk Rate`, `Bwd Avg Bytes/Bulk`, `Bwd Avg Packets/Bulk`, `Bwd Avg Bulk Rate`) were identified strictly on `X_train`, leaving `69` final features.
   - `LabelEncoder` for all `15` multi-class categories was fit strictly on `y_train_multiclass`.
   - `StandardScaler` was fit strictly on `X_train` (`n_samples_seen_ == 2,015,409`; `train_standard_scaler.joblib`) for downstream distance/margin models (SVM, Logistic Regression) in Part 2.
5. **Train-Only Class Imbalance Handling:**
   - `X_test` (`418,844` Normal vs. `85,009` Anomalous, `83.13%` / `16.87%`) remains completely untouched in its natural distribution.
   - Inverse-frequency class weights (`{0: 0.60148, 1: 2.963532}`) and a 1:1 stratified balanced subset (`X_train_balanced`: `680,070` rows = `340,035` Normal + `340,035` Anomalous) were computed strictly from `X_train` and `y_train` only.

### 1.5 Memory Optimization on Consumer Hardware (8 GB RAM)
- **Decision:** Keep exact `float64` precision in RAM (~`1.83 GB` raw footprint) and persist cleaned and split datasets as gzip-compressed CSVs (`.csv.gz`), saving `~75%` disk space without adding external dependencies (`pyarrow`).

### 1.6 Documented CICIDS2017 Dataset Limitations
1. **Severe Rare-Class Scarcity:** Even with 80/20 multi-class stratification, rare attack classes have minimal test representation (`Heartbleed`: `9` train / `2` test; `Web Attack - Sql Injection`: `17` train / `4` test; `Infiltration`: `29` train / `7` test). Binary Normal-vs-Anomalous evaluation in Part 2 mitigates sparse per-class support while per-attack error analysis remains essential.
2. **CICFlowMeter Extraction Artifacts & Lab Environment:** Original CICIDS2017 captures originate from a synthetic July 2017 UNB testbed and contain known flow-extraction bugs (`Fwd Header Length` duplication, `Infinity`/`NaN` division-by-zero rates, negative header wraparounds, and `U+FFFD` label encoding corruption) [Citation needed: Engelen et al., 2021].
3. **Lack of Flow Payload/Temporal Context:** The `MachineLearningCSV` feature set omits IP addresses, timestamps, and raw packet payloads to prevent IP overfitting; consequently, `697` identical feature vectors appeared with conflicting labels and had to be removed.
4. **Scale Consideration for Kernel SVM:** `X_train` (`2.01M` rows) and `X_train_balanced` (`680k` rows) exceed practical `O(n^2)`–`O(n^3)` scaling limits for exact RBF `SVC` on `8 GB` RAM; Part 2 will address this transparently (e.g., `LinearSVC` or documented stratified training subset for kernel SVM).

---

## 2. Passages Requiring Academic Citation in Final M.Tech Report

When drafting Chapter 3 (Methodology) and Chapter 4 (Dataset & Experimental Setup) of the final report:
1. Description of CICIDS2017 generation methodology, Monday–Friday traffic capture profiles, and 78+ CICFlowMeter flow features -> cite **Sharafaldin et al. (2018)**.
2. Discussion of CICIDS2017 quality issues (duplicate headers, `NaN`/`Infinity` flow rates, Windows-1252 label artifacts, and CICFlowMeter anomalies) -> cite **Engelen et al. (2021)**.
3. Reference to Scikit-learn preprocessing (`StandardScaler`, `LabelEncoder`, `train_test_split`, `compute_class_weight`) -> cite **Pedregosa et al. (2011)**.

*(Note: Institutional plagiarism/similarity screening will be performed on the compiled final thesis document prior to submission.)*
