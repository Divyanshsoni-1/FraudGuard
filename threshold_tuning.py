
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load dataset
data = pd.read_csv("dataset/creditcard.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

# Same train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load saved model
bundle = joblib.load("models/fraudguard_model.pkl")

model = bundle["model"]
scaler = bundle["scaler"]

# Prepare test data
X_test = X_test.copy()

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)

# Get fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Test different thresholds
thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

print("\n===== FRAUDGUARD THRESHOLD ANALYSIS =====")

for threshold in thresholds:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

print("\nThreshold analysis completed!")


import matplotlib.pyplot as plt

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]

precision_values = []
recall_values = []
f1_values = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    precision_values.append(
        precision_score(y_test, predictions, zero_division=0)
    )

    recall_values.append(
        recall_score(y_test, predictions, zero_division=0)
    )

    f1_values.append(
        f1_score(y_test, predictions, zero_division=0)
    )

plt.figure(figsize=(9, 5))

plt.plot(thresholds, precision_values, marker='o', label='Precision')
plt.plot(thresholds, recall_values, marker='o', label='Recall')
plt.plot(thresholds, f1_values, marker='o', label='F1 Score')

plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("FraudGuard Threshold Comparison")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
