# FraudGuard – Universal CSV Diagnostics & Automated Fraud Detection

**FraudGuard** is a deployment-hardened, analyst-assisted transaction screening and universal CSV diagnostics platform built with Streamlit, Scikit-learn, Pandas, SHAP, ReportLab, and SQLite.

Opening on **Dashboard** with a direct workflow into **Analyse Transactions**, FraudGuard lets users upload a structured CSV once, automatically assesses data quality on any tabular CSV, and silently routes compatible financial schemas through cryptographically verified internal fraud screening engines.

> **Important Scope & Responsible-Use Notice:** FraudGuard is an analyst decision-support application. It **cannot** predict fraud for arbitrary unrelated CSV schemas, and its outputs must never be used as standalone financial authorization or regulatory certification.

---

## 1. Main Features

- **Focused Landing Upload Experience (`Analyse Transactions`)**: Single centralized CSV upload entry point with collapsible 8-page sidebar navigation.
- **Automatic Internal Model Routing (`core/auto_router.py`)**: Silently selects the matching verified internal screening model when exact required columns exist—never asking public users to pick datasets or ML algorithms.
- **Universal Data Quality & Target Inspection (`views/data_quality.py`)**: Schema-agnostic completeness, duplicate counts, negative numeric & IQR outlier checks, structural Data Quality Score (`0–100`), configurable target distribution analysis, and formula-safe CSV/JSON exports.
- **Operational Analytics & Alert Triage (`views/analytics.py`)**: Sequential trend charts and interactive alert triage workflows (`New`, `Under Review`, `Escalated`, `Resolved – Confirmed Fraud`, `Resolved – Legitimate`).
- **Transaction History & Audit Trail (`views/transaction_history.py`)**: Searchable/filterable transaction table, per-transaction heuristic explanation card, and append-only audit event trail.
- **Model Insights & SHAP Explainability (`views/model_insights.py`)**: Live uploaded label evaluation (strictly when binary ground-truth labels exist), offline reference holdout benchmarks, and global/local `TreeExplainer` SHAP attributions.
- **Executive PDF & Safe CSV Reports (`views/reports.py`)**: ReportLab PDF generation supporting both screened batches and universal-only Data Quality CSVs, with CWE-1236 formula-injection protection across all CSV exports.
- **Governance & Deployment Privacy Settings (`views/settings.py`)**: Decision threshold controls, internal engine SHA-256 verification status, active deployment privacy mode indicator, and online SQLite backup snapshots (when authorized persistence is active).

---

## 2. Architecture Overview

- **Entrypoint (`app.py`)**: Verifies default model integrity on startup and registers 8 independent sidebar pages via `st.navigation()` + `st.Page()`:
  1. `Dashboard` (`views/dashboard.py` — default opening page)
  2. `Analyse Transactions` (`views/analyse_transactions.py` — centralized CSV upload & screening workflow)
  3. `Data Quality` (`views/data_quality.py`)
  4. `Analytics` (`views/analytics.py`)
  5. `Transaction History` (`views/transaction_history.py`)
  6. `Model Insights` (`views/model_insights.py`)
  7. `Reports` (`views/reports.py`)
  8. `Settings` (`views/settings.py`)
- **Backend Modules (`core/`)**:
  - `csv_loader.py`: Resource-bounded CSV reader (`200 MB` / `500,000 rows`), multi-encoding & delimiter detection, header validation, and malformed/binary rejection without silent truncation.
  - `auto_router.py` & `dataset_registry.py`: Independent pipeline specs, isolated preprocessing, and fail-closed schema validation.
  - `model_governance.py`: Pre-deserialization SHA-256, byte-size, manifest schema, feature-order, and `scikit-learn` compatibility verification before `joblib.load()`.
  - `privacy_mode.py`: Enforces explicit deployment persistence policies (`ephemeral`, `authenticated`, `local`), verified identity resolution, and fail-closed user DB isolation.
  - `database.py` & `repository.py`: SQLite WAL storage, atomic schema migrations (`v1`–`v2`), parameterized queries, append-only `audit_events` triggers, and online `backup_database()`.
  - `csv_security.py` & `pdf_report.py`: Spreadsheet formula neutralization and XML-escaped multi-page PDF synthesis.
  - `risk_scoring.py`, `drift_monitoring.py`, `explainability.py`, `trend_analysis.py`, `monitoring.py`.
- **UI Package (`ui/`)**: Shared session defaults/context (`state.py`), sidebar & chrome (`components.py`), runtime caching & persistence guards (`runtime.py`), Plotly charts (`charts.py`), and obsidian/coral dark theme (`styles.py`).

---

## 3. Installation, Virtual Environment & Startup

Verified on **Python `3.14.10`** (compatible with **Python `3.12+`**):

### Windows PowerShell

```powershell
git clone <your-repo-url>
cd FRAUDGUARD

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip check
```

### Linux / macOS Bash

```bash
cd FRAUDGUARD
python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
pip check
```

### Running Locally

1. **Restricted Ephemeral Demo Mode (Default — Safe for Shared / Public Previews):**
   ```powershell
   streamlit run app.py
   ```
   Opens headless-compatible Streamlit at `http://localhost:8501` (`maxUploadSize = 200`, `toolbarMode = "minimal"`, `enableXsrfProtection = true`).

2. **Local Single-User Workstation Mode (Persists History Locally Across Restarts):**
   ```powershell
   $env:FRAUDGUARD_DEPLOYMENT_MODE = "local"
   streamlit run app.py
   ```
   > Only enable `FRAUDGUARD_DEPLOYMENT_MODE=local` on a trusted single-analyst workstation, never on multi-user public hosting.

---

## 4. CSV Upload, Automatic Routing & Unsupported Files

1. Open FraudGuard (**Dashboard** opens by default) and click **Analyse Transactions** to begin.
2. Upload one `.csv` file (up to **`25 MB` / `100,000` rows** in default cloud/ephemeral mode, or up to **`200 MB` / `500,000` rows** in local single-user mode). Oversized files, binary files, malformed CSVs, blank headers, or duplicate headers fail fast with clear error messages and zero silent truncation.
3. **Compatible Transaction Schemas (Automated Routing):**
   - **Schema A (`30` numeric fields):** `Time`, anonymized components `V1`–`V28`, and `Amount`.
   - **Schema B (`7` balance-flow fields):** `step`, `type` (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`), `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`.
   - When validated with finite values and verified artifact hashes, clicking **Analyze Transactions** computes class-1 fraud probabilities, composite risk scores (`0–100`), alert queues, SHAP attributions, and PDF/CSV reports. Extra identifier/context columns are kept for display without altering model inputs.
4. **Unsupported / General Tabular CSVs:**
   - Receive full **Universal Data Quality** metrics (`0–100`), missingness, duplicates, outliers, configurable target class balance checks, and a Data Quality PDF report.
   - Fraud screening, alerts, SHAP, and model benchmarks remain **disabled**—FraudGuard never fabricates fraud predictions for unsupported schemas.

---

## 5. Data Privacy, Persistence & Multi-User Isolation Modes

FraudGuard **never writes full uploaded CSVs or raw transaction feature vectors** to SQLite, regardless of mode. Persistence is controlled exclusively by server-side `FRAUDGUARD_DEPLOYMENT_MODE` (untrusted URL query parameters and unverified headers are ignored):

| Mode (`FRAUDGUARD_DEPLOYMENT_MODE`) | Shared DB Used? | Cross-Session Restoration | Verified Behavior |
|---|---|---|---|
| **`ephemeral`** *(Default when unset)* | **No** | Disabled | Safe for public demos without login. Every visitor stays strictly isolated inside ephemeral session memory; shared `data/fraudguard.db` is never read, written, or exposed for backup download. |
| **`authenticated`** | **No** *(Per-user DB `data/users/<sha256>.db`)* | Scoped strictly to verified signed-in user | Requires verified server-side identity (`st.user.is_logged_in` OIDC OR `FRAUDGUARD_TRUST_PROXY_AUTH=true` with >=16-char `FRAUDGUARD_PROXY_SHARED_SECRET`). Unauthenticated requests **fail closed** to `ephemeral` mode. |
| **`local`** | `data/fraudguard.db` *(or `FRAUDGUARD_DB_PATH`)* | Restores latest batch on startup | Explicit opt-in for single-user local pilot/development workstations only. |

---

## 6. Authentication Requirements & Deployment Prerequisites

FraudGuard does **not** ship a standalone password table or fake in-app login screen. Before deploying to a shared multi-user host, complete these hosting-platform prerequisites:

1. **Public Demo Deployment (No Accounts):** Keep `FRAUDGUARD_DEPLOYMENT_MODE` unset or `"ephemeral"`. Each visitor receives isolated in-memory analysis with zero shared DB access.
2. **Authenticated Multi-User Deployment:**
   - Terminate **TLS/HTTPS** at the reverse proxy or hosting platform.
   - Configure either:
     - **Streamlit Native OIDC** (`st.login` / `[auth]` secrets configured on host via `.streamlit/secrets.toml` outside Git) + `FRAUDGUARD_DEPLOYMENT_MODE=authenticated`, **or**
     - **Authenticated Reverse Proxy** (e.g., OAuth2-Proxy / Cloud IAP / Auth0 proxy) injecting user header (`X-Forwarded-User` or custom `FRAUDGUARD_PROXY_USER_HEADER`) alongside a secret header matching `FRAUDGUARD_PROXY_SHARED_SECRET` (`>= 16` chars, `FRAUDGUARD_TRUST_PROXY_AUTH=true`), blocking external clients from spoofing proxy headers directly.
   - Mount durable private storage for `FRAUDGUARD_USERS_DB_DIR` (if cross-session user persistence is desired).
3. **Never commit** `.streamlit/secrets.toml`, `.env*`, API keys, OAuth secrets, `data/`, or `*.db` files (excluded via `.gitignore`).

### Optional Deployment Environment Variables & Streamlit Secrets

All configuration settings below are read from process environment variables first, falling back safely to Streamlit `st.secrets` (either top-level TOML keys or under `[fraudguard]` in Community Cloud **App Settings → Secrets**):

- `FRAUDGUARD_DEPLOYMENT_MODE`: `ephemeral` (default for Community Cloud), `authenticated`, or `local`
- `FRAUDGUARD_MAX_UPLOAD_MB`: Override CSV byte cap (`1`–`200`; defaults to `25` MB in cloud/ephemeral mode, `200` MB in `local` mode)
- `FRAUDGUARD_MAX_CSV_ROWS`: Override CSV row cap (`1`–`500000`; defaults to `100000` in cloud/ephemeral mode, `500000` in `local` mode)
- `FRAUDGUARD_CLOUD_CONSTRAINED`: Set `"true"` to enforce cloud upload bounds even alongside custom modes
- `FRAUDGUARD_DB_PATH`: Custom SQLite path for `local` mode (default: `data/fraudguard.db`)
- `FRAUDGUARD_USERS_DB_DIR`: Directory for isolated per-user `.db` files in `authenticated` mode (default: `data/users/`)
- `FRAUDGUARD_TRUST_PROXY_AUTH`: `"true"` only behind a verified reverse proxy
- `FRAUDGUARD_PROXY_SHARED_SECRET`: Minimum 16-character shared secret verified against incoming proxy requests (`X-FraudGuard-Proxy-Secret` by default)
- `FRAUDGUARD_PROXY_SECRET_HEADER` / `FRAUDGUARD_PROXY_USER_HEADER`: Override default reverse-proxy header names if required by hosting infrastructure

---

## 7. Streamlit Community Cloud Deployment Preflight

- **Recommended Python Runtime:** Select **Python 3.12** in Streamlit Community Cloud **Advanced Settings** (`numpy==2.5.5`, `scipy==1.18.1`, and `shap==0.54.1` require Python `>=3.12`; keeping `scikit-learn==1.9.1` and `joblib==1.6.0` preserves exact bundled model artifact compatibility). Note: Local preflight runs on Windows Python `3.14.10`; Linux Community Cloud `pip install` execution must still be verified directly on Community Cloud at deploy time.
- **Required Cloud Settings:**
  - Repository branch: `main`, Main file path: `app.py`
  - Secrets (optional; unset defaults cleanly to Restricted Ephemeral Mode):
    ```toml
    FRAUDGUARD_DEPLOYMENT_MODE = "ephemeral"
    FRAUDGUARD_MAX_UPLOAD_MB = "25"
    FRAUDGUARD_MAX_CSV_ROWS = "100000"
    ```
- **Platform Config Precedence:** `.streamlit/config.toml` sets `headless = true`, `enableXsrfProtection = true`, `toolbarMode = "minimal"`, `showErrorDetails = "none"`, and `gatherUsageStats = false`. Streamlit Community Cloud may override server/port/upload settings at the platform ingress layer; FraudGuard enforces `25 MB` / `100,000`-row Python caps before DataFrame construction regardless of server ingress limits.

---

## 8. Backup & Recovery

- In **`local`** or **`authenticated`** mode, create consistent online snapshots using **Settings → Prepare Consistent SQLite Snapshot** or via Python (`core.database.backup_database`), which uses SQLite's transactional online `.backup()` API safely with WAL journals.
- In **`ephemeral`** mode, shared database snapshot downloads are disabled by design.

---

## 9. Model Limitations & Responsible Use

- Offline benchmark figures shown in **Model Insights** represent schema-matched reference holdout evaluations only (`threshold = 0.50` on the 30-feature stratified holdout vs. `0.30` runtime default; chronological simulation holdout on the 7-input schema). They do **not** guarantee real-world fraud detection performance across unseen domains or external institutions.
- Chronological audit testing observed distribution/temporal shift on the 30-feature model, and the 7-input balance-flow benchmark reflects deterministic simulation rules rather than generalized payment-network accuracy.
- Global SHAP evaluates up to the first `500` records for interactive responsiveness; when historical summaries are restored from SQLite in Privacy Mode, SHAP and Amount charts remain disabled until raw CSV data is re-uploaded.

---

## 10. Verification & Deployment Smoke-Test Checklist

```powershell
python -m compileall -q app.py views core ui tests
python -m unittest discover -s tests -v
pip check
python -c "from ui.runtime import verify_all_internal_engines; print(verify_all_internal_engines())"
```

After deploying to Community Cloud, verify:
1. Clean startup lands on **Dashboard** with a clear welcome message, empty state, and CTA to **Analyse Transactions**, plus collapsible sidebar listing all 8 pages.
2. Single CSV uploader enforces configured limit (`25 MB` / `100,000` rows) and rejects malformed/oversized CSVs cleanly.
3. Compatible 30-feature (`test_transactions.csv`) and 7-input (`test_paysim_transactions.csv`) schemas auto-route without user model selection, and unrelated CSVs (`dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv`) run Universal Data Quality only.
4. `Dashboard`, `Data Quality`, `Analytics`, `Transaction History` (Ephemeral notice), `Model Insights`, `Reports` (PDF + CSV downloads), and `Settings` (`Restricted Ephemeral Mode` + `Internal Engine Integrity: Verified`) all operate cleanly across independent visitor tabs without cross-session leakage.
 ## 👨‍💻 Author

**Divyansh Soni**

B.Tech CSE (AI & DS) | JECRC University

Creator and Developer of FraudGuard.

- GitHub: [@Divyanshsoni-1](https://github.com/Divyanshsoni-1)
- Project: [FraudGuard](https://github.com/Divyanshsoni-1/FraudGuard)
- Live Demo: [fraudguard.streamlit.app](https://fraudguard.streamlit.app/)