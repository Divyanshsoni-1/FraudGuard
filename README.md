# FraudGuard – Multi-Dataset Fraud Detection & Universal CSV Diagnostics

**FraudGuard** is a single-tenant, local analyst-assisted transaction screening and dataset diagnostics application built with Streamlit, Scikit-learn, Pandas, SHAP, ReportLab, and SQLite. It supports two independent, cryptographically governed ML pipelines alongside Universal CSV quality & target analysis:
1. **Credit Card Fraud (`creditcard`)**: Frozen `RandomForestClassifier` + `StandardScaler` (`models/fraudguard_model.pkl`, 30 PCA & scaled inputs).
2. **PaySim Mobile Money Fraud (`paysim`)**: Chronologically trained `HistGradientBoostingClassifier` (`models/paysim_fraud_model.pkl`, 7 raw inputs expanded into 18 deterministic balance & behavioral features, strictly excluding identifier and leakage columns).

> **Important Scope Notice:** FraudGuard is prepared for a **controlled local, single-tenant analyst-assisted pilot**. It is not certified for autonomous banking-grade transaction authorization, compliance sign-off, or multi-tenant cloud production deployment.

---

## Project Overview

### Problem Statement & Objectives
Analysts evaluating heterogeneous CSV exports frequently encounter mismatched schemas, missing/duplicate values, distribution drift, and opaque model scores. FraudGuard addresses this by separating **Universal Data Quality & Target Analysis** (which safely accepts arbitrary structured CSVs) from **Schema-Gated ML Fraud Prediction** (which enforces the exact 30-feature credit-card fraud schema before running inference), while persisting operational history and alert triage decisions locally.

### Main Capabilities
- **Single Centralized Upload Entry Point (`Analyse Transactions`)**: Upload a CSV once and retain the active dataset, compatibility diagnostics, predictions, risk scores, drift results, and SHAP context consistently across all dashboard sections.
- **Universal Data Quality & Configurable Target Detection**: Computes structural completeness, duplicates, negative numeric counts, IQR outliers, structural Data Quality Score (`0–100`), and auto-detects or lets analysts select fraud (`Class`, `isFraud`, `fraud`, `is_fraud`, `fraud_bool`) vs. general classification targets (`Churn`, `Exited`, `Survived`, `target`, `label`, `outcome`) without assuming non-fraud labels represent fraud.
- **Verified Production ML Pipeline**: Enforces SHA-256, byte size, manifest schema, feature order, and `scikit-learn` compatibility checks prior to `joblib.load()`.
- **Dual Probability & Composite Risk Scoring**: Separates threshold-governed `Prediction` (`Fraud`/`Normal`) from threshold-invariant composite `Risk Score (0–100)` and 4-tier `Risk Category` (`Low`, `Medium`, `High`, `Critical`).
- **Explainable AI (SHAP) & Trend Analytics**: Computes global and per-transaction `TreeExplainer` SHAP contributions and sequential (`Time` / `step` / datetime) trend analytics without fabricating calendar dates.
- **Runtime Drift & OOD Monitoring**: Compares compatible incoming batches against the training-only reference quantiles stored in `models/model_manifest.json` using Population Stability Index (PSI), out-of-distribution rates, and time-range extrapolation notices.
- **Fraud Monitoring Center & SQLite Persistence**: Persists compatible analysis batches, minimal transaction history (privacy mode), alerts (`New`, `Under Review`, `Escalated`, `Resolved – Confirmed Fraud`, `Resolved – Legitimate`), analyst notes, and append-only audit events in `data/fraudguard.db`.
- **Secure Exports**: Neutralizes CSV spreadsheet formula injection (`=`, `+`, `-`, `@` including leading whitespace/control chars) and XML-escapes dynamic text before ReportLab PDF generation.

### Intended Users
- Security/fraud analysts and data science evaluators reviewing uploaded transaction batches in a local, single-tenant, human-in-the-loop environment.

### Technology Stack
- **Runtime & UI**: Python `3.14.10` (verified), Streamlit `1.67.0`, Plotly `7.2.0`, Custom CSS
- **Machine Learning & Explainability**: Scikit-learn `1.9.1`, SHAP `0.54.1`, SciPy `1.18.1`, Joblib `1.6.0`
- **Data & Visualization**: Pandas `3.1.2`, NumPy `2.5.5`, Matplotlib `3.11.2`, Seaborn `0.13.2` (offline exploration)
- **Persistence & Reporting**: SQLite (WAL mode, parameterized SQL, triggers), ReportLab `5.1.3`

---

## Architecture

- **Frontend (`app.py`, `ui/charts.py`, `ui/styles.py`)**: 10-page Streamlit dashboard (`Overview`, `Analyse Transactions`, `Data Quality`, `Transaction Trend Analysis`, `Fraud Monitoring Center`, `Transaction History`, `Model Performance`, `Explainable AI`, `PDF Reports & Analytics`, `About FraudGuard`) backed by a centralized active-dataset session state.
- **Core Backend (`core/`)**:
  - `dataset_registry.py`: Centralized registry isolating Credit Card (`creditcard`) and PaySim (`paysim`) artifacts, preprocessing, feature spaces, thresholds, and manifests.
  - `paysim_pipeline.py`: Leakage-safe PaySim feature engineering (7 raw inputs → 18 deterministic features) and chronological training/evaluation pipeline.
  - `model_governance.py`: Pre-deserialization SHA-256, size, manifest, feature-order, and runtime compatibility verification.
  - `schema_compatibility.py`: Structural profiling and schema gates for Credit Card (`Time`, `V1`–`V28`, `Amount`) and PaySim (`step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`).
  - `data_quality.py`: Structural quality checks, target candidate separation, and class imbalance metrics.
  - `risk_scoring.py`: Threshold-independent composite risk scoring (`0–100`) and factor explanations.
  - `drift_monitoring.py`: Runtime PSI and OOD monitoring against training-only reference quantiles.
  - `explainability.py`: `TreeExplainer` global and per-transaction SHAP calculations.
  - `trend_analysis.py`: UI-independent trend detection, filtering, KPIs, and case-insensitive `Amount` handling.
  - `monitoring.py`: Deterministic alert synchronization and workflow transition validation.
  - `csv_security.py`: Formula injection neutralization (`'` prefix on risky string cells) without mutating DataFrames or numeric values.
  - `pdf_report.py`: XML-escaped multi-page ReportLab PDF report generation.
  - `database.py` & `repository.py`: Single-tenant SQLite persistence (`data/fraudguard.db`), schema migrations, WAL mode, composite foreign keys, deduplication, and append-only `audit_events`.

---

## Installation & Verification (Windows PowerShell)

1. **Verify Python Version** (verified on Python `3.14.10`; Python `3.12+` supported by pinned dependencies):

```powershell
python --version
```

2. **Create and Activate Virtual Environment**:

```powershell
cd "C:\Users\Divyansh Soni\Desktop\FRAUDGUARD"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. **Install Tested Pinned Dependencies**:

```powershell
pip install -r requirements.txt
pip check
```

4. **Verify Model Artifact & Governance Manifest**:

```powershell
python -c "from core.model_governance import verify_model_artifact; res = verify_model_artifact('models/fraudguard_model.pkl', 'models/model_manifest.json'); print('verified:', res['verified'], 'errors:', res['errors'])"
```

Expected output: `verified: True errors: []`. Expected SHA-256 of `models/fraudguard_model.pkl`: `e9daf460d3b3d838beb9b7c89f713db176a4a1a6d34d6c84c44e1ecad6bb1547`.

5. **Start FraudGuard**:

```powershell
streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`).

> **Note:** Always launch Streamlit from a fresh `venv` process after code updates so Python does not hold stale modules across hot reloads.

---

## Dataset Compatibility

### Universal Data Quality Analysis
Accepts arbitrary structured CSV files (up to `200 MB` configured in `.streamlit/config.toml`) and computes:
- Row/column counts and column data types
- Missing values per column and overall missingness
- Exact duplicate row counts
- Negative numeric values and IQR outlier counts
- Auto-detected or manual target class distribution & imbalance status (`Fraud Target Analysis`, `General Classification Target Analysis`, or `No Target Selected`)
- Structural Data Quality Score (`0–100`)

**Example (`dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 × 21):** Retained across all dashboard navigation for Universal Data Quality diagnostics (`Churn` detected as **General Classification Target Analysis**, never mislabeled as fraud), while ML fraud scoring, alerts, and SHAP remain blocked.

### Supported ML Fraud Prediction Pipelines

#### 1. Credit Card Fraud (`Time`, `V1`–`V28`, `Amount`)
FraudGuard's frozen production `RandomForestClassifier` + `StandardScaler` (`models/fraudguard_model.pkl`) requires all **30 exact numeric features** (`Time`, `V1`–`V28`, `Amount`) with no missing or non-finite values. Sample compatible CSV: `test_transactions.csv` (`100` transactions).

#### 2. PaySim Mobile Money Fraud (`step`, `type`, `amount`, balance columns)
FraudGuard's PaySim `HistGradientBoostingClassifier` (`models/paysim_fraud_model.pkl`, `models/paysim_model_manifest.json`) validates 7 raw inputs (`step`, `type`, `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`), engineers 18 deterministic balance/behavioral features, and strictly excludes `nameOrig`, `nameDest`, `isFlaggedFraud`, and `isFraud` to eliminate leakage. Sample compatible holdout CSV: `test_paysim_transactions.csv` (`500` untouched transactions from `step > 550`). Datasets missing any required input are blocked from ML inference so no fabricated fraud predictions are ever produced.

---

## Scoring, Explainability, Drift & Governance

- **Fraud Probability vs. Composite Risk Score**:
  - `Fraud Probability (%)` is the raw Random Forest class-1 probability scaled to `0–100%`, compared against the active classification threshold (default `0.30`) to assign `Prediction` (`Fraud` or `Normal`).
  - `Risk Score (0–100)` combines model probability with heuristic structural indicators (`Amount` baseline z-score via `StandardScaler` and PCA `V1`–`V28` magnitude anomalies) and maps to four **Risk Categories** (`Low` `< 30`, `Medium` `30–64.99`, `High` `65–84.99`, `Critical` `85–100`) independently of threshold slider adjustments.
- **SHAP Methodology**: Uses `shap.TreeExplainer` on scaled model inputs (`max_samples=500` global summary) to attribute Fraud-class probability shifts without modifying predictions or risk scores.
- **Drift Monitoring Methodology & Limitations**: Computes 10-bin quantile PSI on `Time`, `Amount`, `V1`, `V3`, `V28`, `V25` and OOD rates against training-only reference quantiles in `models/model_manifest.json`. Drift metrics are advisory signals only, sensitive to small batches (`< 50` rows), and detect distributional change (such as `Time` extrapolation beyond `0–172,792` seconds) rather than ground-truth fraud rates.
- **Model Governance**: `models/model_manifest.json` tracks model ID (`FraudGuard Random Forest`), version (`1.0.0`), artifact SHA-256, byte size, `scikit-learn` version (`1.9.1`), exact ordered feature schema, scaler parameters, and default threshold (`0.30`).

---

## SQLite Persistence, Privacy Mode & Backup

- **Schema (`data/fraudguard.db`)**: Normalized tables (`schema_migrations`, `analysis_batches`, `transaction_history`, `alerts`, `audit_events`) using parameterized SQL, `PRAGMA foreign_keys = ON`, explicit transactions, and WAL mode (`journal_mode=WAL`). Excluded from Git via `.gitignore` (`data/`, `*.db`, `*.db-wal`, `*.db-shm`).
- **Append-Only Audit History**: `audit_events` tracks batch completion, incompatible uploads, threshold changes, alert creation, analyst status transitions, and analyst notes; SQLite triggers (`BEFORE UPDATE` / `BEFORE DELETE`) block silent tampering or deletion.
- **Privacy Mode**: Full uploaded CSV files, raw `V1`–`V28` PCA vectors, `Time`, `Amount`, and extra PII columns are **never** stored in SQLite. On application restart, only minimal transaction history, alerts, notes, and batch metadata restore; live SHAP explanations, `Amount` scatter plots, and Data Quality column checks require re-uploading the CSV.
- **Online Backup & Recovery**: Create consistent snapshots while FraudGuard is running via Python rather than copying live `-wal`/`-shm` files directly:

```powershell
python -c "from core.database import backup_database; print('Backup written to:', backup_database('data/fraudguard.db', 'data/fraudguard_backup.db'))"
```

---

## Testing & Verification

```powershell
python -m py_compile app.py (Get-ChildItem core,ui,tests -Filter *.py | ForEach-Object { $_.FullName })
python -m unittest discover -s tests -v
```

- All unit test modules live in `tests/` (`test_csv_security.py`, `test_database.py`, `test_dataset_registry.py`, `test_paysim_pipeline.py`, `test_repository.py`, `test_schema_compatibility.py`, `test_target_detection.py`, `test_risk_scoring.py`, `test_explainability.py`, `test_monitoring.py`, `test_drift_monitoring.py`, `test_model_governance.py`, `test_model_evaluation.py`, `test_experiments.py`, `test_phase4_audit.py`, `test_pdf_report.py`, `test_trend_analysis.py`).
- Offline training/evaluation research scripts (`train_model.py`, `evaluate_model.py`, `run_experiments.py`, `run_phase4_audit.py`) are preserved separately from the production model artifact.

---

## Troubleshooting & Known Limitations

- **`ImportError` after code edits in an already-running Streamlit terminal**: Stop the old Streamlit server and launch a fresh `streamlit run app.py` inside the activated `venv` so Python reloads updated `core/` modules cleanly.
- **Upload Size Limit**: Configured to `200 MB` in `.streamlit/config.toml` (`maxUploadSize = 200`); larger files such as full PaySim (~493 MB) must be sampled before upload.
- **Domain Scope**: The bundled Random Forest artifact is trained on historical European credit-card PCA features (`Time`, `V1`–`V28`, `Amount`). Chronological holdout evaluation (Phase 4) documented temporal distribution shift; model outputs require analyst review and do not constitute autonomous banking authorization or regulatory certification.
