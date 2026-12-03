"""Guarded training & serialization script (protected against accidental overwrite).

Uses the leakage-free 60/20/20 stratified split methodology (training scaler + estimator
only on the 60% training fold). Refuses to overwrite an existing production artifact
at models/fraudguard_model.pkl unless '--overwrite-model' is explicitly passed on CLI.
"""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from core.model_evaluation import DEFAULT_RANDOM_STATE, build_stratified_splits

MODEL_PATH = Path("models/fraudguard_model.pkl")


def main() -> None:
    """Train and optionally serialize model only when explicitly permitted."""
    if MODEL_PATH.exists() and "--overwrite-model" not in sys.argv:
        raise RuntimeError(
            f"Refusing to overwrite protected production artifact '{MODEL_PATH}'. "
            "Pass '--overwrite-model' explicitly only when intentionally replacing the model."
        )

    data = pd.read_csv("dataset/creditcard.csv")
    splits = build_stratified_splits(
        data,
        target_col="Class",
        train_ratio=0.60,
        val_ratio=0.20,
        test_ratio=0.20,
        random_state=DEFAULT_RANDOM_STATE,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced_subsample",
        random_state=DEFAULT_RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(splits["X_train"], splits["y_train"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "scaler": splits["scaler"],
            "features": splits["features"],
        },
        MODEL_PATH,
    )
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
