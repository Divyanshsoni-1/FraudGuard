
import pandas as pd

# Load original dataset
data = pd.read_csv("dataset/creditcard.csv")

# Separate normal and fraud transactions
normal = data[data["Class"] == 0].sample(
    n=80, random_state=42
)

fraud = data[data["Class"] == 1].sample(
    n=20, random_state=42
)

# Combine transactions
test_data = pd.concat([normal, fraud])

# Remove original labels
test_data = test_data.drop(columns=["Class"])

# Save test file
test_data.to_csv(
    "test_transactions.csv",
    index=False
)

print("Test CSV created successfully!")
print("Total transactions:", len(test_data))
