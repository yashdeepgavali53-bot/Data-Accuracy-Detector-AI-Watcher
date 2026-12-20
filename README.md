# 🛡️ Data Accuracy Detector & AI Watcher
**Universal Data Quality Intelligence, Governance & ML Reliability Platform**

An end-to-end, industry-independent Data Engineering and Machine Learning evaluation platform built with Python, Streamlit, NumPy/Pandas, Scikit-Learn, SQLAlchemy, and Groq LLaMA-3.3.

---

## 🎯 Core Capabilities
1. **Option A — Dataset Quality & Logic Audit:**
   - **Two-Layer Scoring:** Separates **Syntactic Hygiene** (missing values, post-normalization deduplication, fuzzy spelling repair, E.164 international phone & email validation, IQR outliers) from **Semantic & Policy Compliance** (cross-column clinical contradictions, financial reconciliation, HR/Manufacturing/Retail rules).
   - **Three Validation Purpose Modes:** Standard Data Hygiene, Strict Target Term & Threshold Audit, and Cross-Column Logic Check.
   - **Multi-Modal Ingestion:** Audits tabular files (`.csv`, `.xlsx`), semi-structured feeds (`.json`, `.xml` with schema drift checks), documents (`.pdf`, `.docx`), and media (OpenCV blur checks, EasyOCR, Whisper transcription).
2. **Option B — ML Model Evaluation & Risk Auditor:**
   - Evaluates **Classification** (Sensitivity/Recall, Specificity, FNR, Confusion Matrix, ROC-AUC) and **Regression** (R², MAE, RMSE, MSE) models.
   - **Healthcare Safety Guardrails:** Prevents the *Accuracy Paradox* by enforcing configurable Sensitivity targets and flagging high False Negative Rates.
   - **Leakage & Drift Monitoring:** Detects target leakage, high-cardinality ID memorization, and baseline vs. production distribution Z-shifts.
3. **Enterprise Governance, Privacy & Persistence:**
   - **PII Protection (`privacy_engine.py`):** Automatically masks emails, phone numbers, and patient/customer IDs prior to external LLM summarization.
   - **Cryptographic Data Lineage (`data_lineage.py`):** Generates unique UTC Run IDs, SHA-256 dataset fingerprints, and downloadable JSON governance manifests.
   - **SQL Warehouse Integration (`database_connector.py`):** Persists audit runs, violation logs, and cleaned tables to SQLite (default) or external SQL Server / PostgreSQL databases via SQLAlchemy.

---

## 📊 Verified Benchmark Performance
* **20-Million-Row Scalability Test (`enterprise_20m_under_2gb.csv`, 1.47 GB):**
  - Processed **2,00,00,000 rows** in **1,105.44s (~18,092 rows/sec)** via memory-safe 1M-row chunked streaming with zero crashes or memory leaks.
* **Ground-Truth Accuracy Benchmark (`benchmark/evaluate_ground_truth.py`, 10,000 rows / 500 injected errors):**
  - **Precision:** `99.75%` | **Specificity:** `99.99%` | **Recall:** `79.80%` | **F1-Score:** `88.67%` | **Speed:** `13,133 rows/sec`
* **Automated Software Verification (`tests/test_platform.py`):**
  - `8 / 8` `pytest` integration tests passing across syntactic hygiene, clinical rules, ML safety alerts, JSON schema drift, baseline drift, and SQL persistence.

---

## 🏗️ Modular Architecture
```text
Data_Accuracy_detector/
├── app.py                      # Streamlit multi-mode UI & streaming orchestrator
├── validator_engine.py         # Vectorized syntactic hygiene & fuzzy repair engine
├── domain_rules.py             # Cross-column logic & multi-industry rule engine
├── schema_validator.py         # Automatic schema profiler & type validator
├── model_evaluator.py          # Classification/Regression metrics & clinical safety alerts
├── leakage_detector.py         # Target leakage & ID overfitting diagnostics
├── drift_monitor.py            # Baseline vs. current schema & Z-shift drift monitor
├── privacy_engine.py           # PII redaction before external AI API calls
├── data_lineage.py             # SHA-256 fingerprinting & JSON governance manifests
├── database_connector.py       # SQLAlchemy persistence & historical quality trends
├── cleaners/                   # Semi-structured (JSON/XML), document & media parsers
├── agents/                     # Groq LLaMA-3.3 executive briefing & SMTP alert agents
├── benchmark/                  # 20M-row generator, PDF audit runner & ground-truth evaluator
└── tests/                      # Automated pytest verification suite
```

---

## 🚀 Quick Start
```bash
pip install -r requirements.txt
python -m pytest -v
streamlit run app.py
```