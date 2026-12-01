
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Split dataset (same split used during training)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load saved model and scaler
bundle = joblib.load("models/fraudguard_model.pkl")

model = bundle["model"]
scaler = bundle["scaler"]

# Prepare test data
X_test = X_test.copy()

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Make predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

# Evaluation
print("\n===== FRAUDGUARD MODEL EVALUATION =====")

print("Accuracy:",
      accuracy_score(y_test, predictions))

print("Precision:",
      precision_score(y_test, predictions))

print("Recall:",
      recall_score(y_test, predictions))

print("F1 Score:",
      f1_score(y_test, predictions))

print("ROC-AUC Score:",
      roc_auc_score(y_test, probabilities))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report:")
print(classification_report(y_test, predictions))
