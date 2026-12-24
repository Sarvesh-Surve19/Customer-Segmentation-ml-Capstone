"""Prediction helpers for saved WDBC models."""
from pathlib import Path
import joblib
import pandas as pd
from data_preprocessing import load_dataset

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "random_forest_tuned.joblib"


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict_one(features: dict, model=None):
    X, _ = load_dataset()
    row = pd.DataFrame([features], columns=X.columns)
    model = model or load_model()
    prediction = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    return {"label": "Malignant" if prediction else "Benign", "malignant_probability": probability}
