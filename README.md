# FraudGuard – Credit Card Fraud Detection System

**FraudGuard** is a machine learning-based credit card fraud detection dashboard built with Streamlit, Scikit-learn, Pandas, Joblib, and Plotly. It loads a pre-trained Random Forest model and `StandardScaler` pipeline to score uploaded transaction CSVs, classify suspicious activity with a configurable probability threshold, and provide interactive diagnostics and exportable CSV reports.

## Key Features

- **Framed Dark Fintech Dashboard**: Obsidian charcoal UI with coral/crimson accents, animated hero backdrop (`prefers-reduced-motion` compliant), and responsive desktop/tablet/mobile layout.
- **CSV Batch Screening**: Upload CSV transaction files containing `Time`, `V1`–`V28`, and `Amount` with automated column and numeric validation.
- **Configurable Classification Threshold**: Adjust the detection threshold (`0.05`–`0.95`, default `0.30`) with instant recalculation of fraud predictions and summary metrics.
- **Interactive Visualizations**: Plotly transaction distribution donut chart, per-transaction fraud probability bar chart with threshold line, feature importance chart, and amount-vs-probability scatter plot.
- **Transaction History & Forensics**: Search and filter by prediction (`Fraud` / `Normal`), risk tier (`High` / `Medium` / `Low`), sort order, inspect individual transaction feature profiles, and download full or filtered CSV reports.

## Technology Stack

- **Application & UI**: Python, Streamlit, Custom CSS, Plotly
- **Machine Learning**: Scikit-learn (`RandomForestClassifier`, `StandardScaler`), Joblib
- **Data Processing**: Pandas, NumPy
- **Offline Evaluation Scripts**: Matplotlib, Seaborn (`data_analysis.py`)

## Project Structure

```text
FRAUDGUARD/
├── .streamlit/
│   └── config.toml            # Theme, headless server, upload & telemetry settings
├── assets/
│   └── coral_smoke_bg.png     # Hero card atmospheric backdrop
├── models/
│   └── fraudguard_model.pkl   # Pre-trained Random Forest, scaler & feature list (~3.48 MB)
├── ui/
│   ├── __init__.py
│   ├── charts.py              # Interactive Plotly chart builders
│   └── styles.py              # Dark glassmorphism CSS & responsive layout rules
├── app.py                     # Main Streamlit application entrypoint
├── create_test_data.py        # Helper to generate anonymized sample test CSV
├── data_analysis.py           # Offline dataset exploration script
├── evaluate_model.py          # Offline test-split evaluation metrics
├── preprocess.py              # Offline preprocessing verification script
├── save_model.py              # Offline model training & joblib serialization
├── threshold_tuning.py        # Offline threshold precision/recall evaluation
├── train_model.py             # Offline model comparison script
├── test_setup.py              # Dependency import verification
├── test_transactions.csv      # 100 anonymized sample transactions for testing
├── requirements.txt           # Production Python dependencies
├── .gitignore
└── README.md
```

> **Note:** The raw training dataset (`dataset/creditcard.csv`, ~150.8 MB) is excluded via `.gitignore` and is not required at runtime because the dashboard uses the serialized pipeline in `models/fraudguard_model.pkl`.

## Model Performance

Evaluated on the stratified 80/20 test split (`56,962` test samples) via `evaluate_model.py`:

| Metric | Result |
|---|---:|
| Accuracy | 99.95% |
| Precision (Fraud) | 96.00% |
| Recall (Fraud) | 73.47% |
| F1-Score (Fraud) | 83.24% |
| ROC-AUC | 95.29% |

Default interactive dashboard threshold: `0.30`.

## Local Setup

1. Clone the repository:

```bash
git clone https://github.com/Divyanshsoni-1/FraudGuard.git
cd FraudGuard
```

2. Create and activate a virtual environment (Python 3.12+ recommended):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Run FraudGuard:

```bash
streamlit run app.py
```

5. Test with the included sample dataset by uploading `test_transactions.csv` inside **Analyse Transactions**.

## Streamlit Community Cloud Deployment

1. **Commit & Push All Required Files** to your GitHub repository (`main` branch):
   - Ensure `app.py`, `ui/`, `assets/coral_smoke_bg.png`, `models/fraudguard_model.pkl`, `.streamlit/config.toml`, `requirements.txt`, and `test_transactions.csv` are committed and pushed.
   - Confirm `dataset/creditcard.csv` and `venv/` remain excluded via `.gitignore`.
2. **Create App on Streamlit Community Cloud**:
   - Sign in at [share.streamlit.io](https://share.streamlit.io) and click **Create app**.
   - Select repository `Divyanshsoni-1/FraudGuard`, branch `main`, and main file path `app.py`.
3. **Select Python Runtime**:
   - Under **Advanced settings**, choose **Python 3.12** or **Python 3.13** (required by `numpy>=2.2.0` and `scikit-learn==1.9.1`).
4. **Deploy**:
   - Click **Deploy**. No secrets or `packages.txt` system packages are required.

## Limitations

- The model is trained on a historical anonymized dataset and may not generalize to all real-world card transaction distributions.
- Fraud probability scores are model outputs and are not guaranteed to represent calibrated real-world financial risk.
- Intended for educational and demonstration purposes rather than standalone financial authorization.

## Author

**Divyansh Soni**  
B.Tech – Computer Science Engineering (AI & Data Science)
