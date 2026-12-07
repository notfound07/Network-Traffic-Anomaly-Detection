# Development Progress Log

**Project:** An Intelligent Machine Learning-Based Framework for Network Traffic Anomaly Detection  
**Specification Source:** `Network_Traffic_Anomaly_Detection_Viva_Presentation.pptx`

---

## Part 1 – Dataset Collection and Preprocessing (Completed & Verified on Official CICIDS2017 Data)

| Task | Status | Notes / Verification |
| --- | --- | --- |
| 1. Create complete project folder structure | Completed | Created `dataset/`, `src/`, `backend/`, `frontend/`, `saved_models/`, `results/`, `scripts/`, `documentation/`, `tests/`, `logs/`, `notebooks/`. |
| 2. Create and configure Python virtual environment | Completed | Created `.venv` using macOS system Python `3.9.6`; configured `.vscode/settings.json`. |
| 3. Install and document dependencies | Completed | Installed `numpy==2.0.2`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `scipy==1.13.1`, `joblib==1.5.3`, `matplotlib==3.9.4`, `seaborn==0.13.2`; pinned in `requirements.txt`. |
| 4. Obtain CICIDS2017 from official source | Completed | Downloaded and extracted all 8 official `MachineLearningCVE/*.csv` files into `dataset/raw/MachineLearningCVE/`. Verified `8/8` coverage (`2,830,743` raw flow records). |
| 5–7. Load, explore, and audit raw dataset | Completed | Audited `2,830,743` rows x `78` columns (`Fwd Header Length.1` dropped from `79` raw headers); detected `1,358` missing, `4,376` infinite, `308,381` raw duplicates, `150` invalid negative flow/header rows, and `4.0762:1` raw binary imbalance. Suitability verified (`SUITABLE`). |
| 8–13. Clean, encode, handle imbalance, split without leakage, save outputs, graphs & reports | Completed & Audited | Retained `2,519,262` cleaned rows (`88.9965%`); removed `8` train-only zero-variance columns (`69` final features); stratified 80/20 split (`X_train=2,015,409`, `X_test=503,853`); verified `0` row-hash overlap between train and test; verified `StandardScaler` fit strictly on `X_train`; built train-only 1:1 balanced subset (`680,070` rows); generated 5 EDA PNGs and Markdown/JSON reports. |
| 14. Real-data bug discovery & fixes | Completed | Fixed 3 real-data issues: (a) preserved `float64` before deduplication (`22,614` false duplicate merges avoided), (b) removed `35` overflow negative header rows while preserving `Flow IAT Min` jitter (`4/11` Heartbleed rows), and (c) dropped `1,394` feature-identical cross-label conflict rows to guarantee zero train/test feature overlap. |
| 15. Unit & integration verification | Completed | `8/8` tests in `tests/test_part1_pipeline.py` pass; full real-dataset integrity assertions verified. |

---

## Upcoming Phases

- **Part 2 – Machine Learning Implementation:** Decision Tree, Random Forest, SVM, Logistic Regression training, Joblib persistence, confusion matrices, and evaluation comparison.
- **Part 3 – Backend and Frontend Development:** Flask REST API + responsive cybersecurity dashboard.
- **Part 4 – Integration, Testing and Final Documentation:** Full end-to-end verification, unseen CSV testing, technical documentation, M.Tech report, final slides, and Viva Q&A.
