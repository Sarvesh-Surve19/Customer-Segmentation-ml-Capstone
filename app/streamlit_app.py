"""Streamlit UI for an educational WDBC prediction demonstration."""
import sys
from pathlib import Path
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data_preprocessing import load_dataset
from predict import load_model, predict_one

st.set_page_config(page_title="Breast Cancer Prediction", page_icon="", layout="wide")
st.title("Breast Cancer Diagnosis Prediction")
st.caption("Educational machine-learning demonstration using the Wisconsin Diagnostic Breast Cancer dataset")
st.warning("This application is for education only. It is not a medical diagnostic tool and must not be used for patient-care decisions.")

X, _ = load_dataset()
model = load_model()
st.write("Enter the 30 numeric measurements below. The model estimates the probability of the malignant class.")
with st.form("prediction_form"):
    values = {}
    cols = st.columns(3)
    for i, feature in enumerate(X.columns):
        values[feature] = cols[i % 3].number_input(feature, value=float(X[feature].median()), format="%.6f")
    submitted = st.form_submit_button("Run prediction", type="primary")
if submitted:
    result = predict_one(values, model)
    st.subheader(f"Prediction: {result['label']}")
    st.metric("Estimated malignant probability", f"{result['malignant_probability']:.1%}")
    st.progress(result["malignant_probability"])
    st.info("The probability is produced by a model trained on a historical dataset. It has not been clinically calibrated or validated for individual diagnosis.")
