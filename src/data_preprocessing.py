"""Data loading and preprocessing helpers for the WDBC classification project."""
from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "malignant"


def load_dataset() -> Tuple[pd.DataFrame, pd.Series]:
    """Load the scikit-learn copy of the UCI WDBC dataset.

    scikit-learn encodes malignant as 0 and benign as 1. This function
    recodes malignant to the positive class (1) for screening-oriented recall.
    """
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data.copy()
    y = pd.Series((dataset.target == 0).astype(int), name=TARGET, index=X.index)
    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series):
    """Create a stratified, reproducible 80/20 train-test split."""
    return train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )


def data_quality_report(X: pd.DataFrame, y: pd.Series) -> dict:
    """Return basic quality checks used by the analysis."""
    return {
        "rows": int(X.shape[0]),
        "columns": int(X.shape[1]),
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(X.duplicated().sum()),
        "malignant_count": int(y.sum()),
        "benign_count": int((y == 0).sum()),
    }


if __name__ == "__main__":
    X, y = load_dataset()
    print(data_quality_report(X, y))
