
import joblib
import pandas as pd
import streamlit as st

from config import (
    MODEL_PATH,
    FEATURES
)


@st.cache_resource
def load_model():
    """Load the saved Ridge pipeline."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def prepare_features(data):
    """Validate and arrange the 16 model features."""

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    missing = [
        feature for feature in FEATURES
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    return data[FEATURES].copy()


def predict_icu_utilization(data):
    """Return the model's day-7 prediction."""

    model = load_model()
    X = prepare_features(data)

    prediction = model.predict(X)

    return float(prediction[0])


def utilization_status(value, low=0.70, high=0.85):

    if value < low:
        return "Low", "success"

    elif value < high:
        return "Moderate", "warning"

    return "High", "error"


def load_csv(path):

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()
