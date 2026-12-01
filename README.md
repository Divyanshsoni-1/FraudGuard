# FraudGuard – Credit Card Fraud Detection System

FraudGuard is a machine learning-based application designed to detect potentially fraudulent credit card transactions. It uses a trained Random Forest classification model and provides an interactive dashboard built with Streamlit.

## Features

- Credit card transaction dataset analysis
- Data preprocessing and feature scaling
- Fraud detection using Random Forest
- Fraud prediction with a configurable threshold
- Fraud probability score for each transaction
- Interactive Streamlit dashboard
- CSV file upload for transaction analysis
- Summary statistics and visualizations
- Transaction filtering and search
- Individual transaction details
- Downloadable prediction reports

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## Project Structure

```text
FRAUDGUARD/
│
├── dataset/
│   └── creditcard.csv
│
├── models/
│   └── fraudguard_model.pkl
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── data_analysis.py
├── preprocess.py
├── train_model.py
├── save_model.py
├── evaluate_model.py
├── threshold_tuning.py
├── create_test_data.py
├── test_setup.py
├── requirements.txt
└── README.md
```

## Model Performance

The Random Forest model was evaluated using a stratified train-test split.

| Metric | Result |
|---|---:|
| Accuracy | 99.95% |
| Precision (Fraud) | 96% |
| Recall (Fraud) | 73.47% |
| F1-Score (Fraud) | 83.24% |
| ROC-AUC | 95.29% |

A prediction threshold of 0.3 was selected during threshold experimentation to balance precision and recall. This threshold is experimental and requires validation on a separate validation dataset.

## Installation and Setup

1. Clone the repository:

```bash
git clone <your-repository-link>
```

2. Open the project folder:

```bash
cd FRAUDGUARD
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the application:

```bash
streamlit run app.py
```

## Dataset

The project uses a credit card transaction dataset containing transaction details and a target class indicating normal or fraudulent transactions.

The dataset contains highly imbalanced transaction classes, making fraud detection a challenging classification problem.

## Limitations

- The model is trained on a historical dataset and may not generalize to all real-world transactions.
- Fraud probability scores are model outputs and are not guaranteed to represent calibrated real-world risk.
- The selected prediction threshold requires further validation.
- This project is intended for educational and demonstration purposes, not real-world financial decision-making.

## Future Improvements

- Try additional machine learning algorithms.
- Improve fraud detection recall.
- Add a separate validation and test pipeline.
- Deploy the application online.
- Explore real-time transaction monitoring.

## Author

**Divyansh Soni**  
B.Tech – Computer Science Engineering (AI & Data Science)

