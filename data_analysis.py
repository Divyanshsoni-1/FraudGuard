import pandas as pd

# Load transaction dataset
data = pd.read_csv("dataset/creditcard.csv")

# Display first five records
print("\nFirst Five Transactions:")
print(data.head())

# Dataset information
print("\nDataset Information:")
print(data.info())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Count fraud and normal transactions
print("\nTransaction Distribution:")
print(data["Class"].value_counts())


# Visualize transaction distribution

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(7, 5))

sns.countplot(x="Class", data=data)

plt.title("Normal vs Fraud Transactions")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

plt.xticks([0, 1], ["Normal", "Fraud"])

plt.show()