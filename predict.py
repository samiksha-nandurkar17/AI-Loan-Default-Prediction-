import json
import pickle
from pathlib import Path

import joblib
import pandas as pd

from config import Config

MODEL_PATH = Config.MODEL_PATH


def load_model_artifacts():
    """Load the trained model artifact and metadata."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact is not available. Please train the model first.")
    artifact = joblib.load(MODEL_PATH)
    return artifact


def build_feature_frame(payload):
    """Convert form input into a DataFrame for prediction."""
    feature_names = [
        "Gender",
        "Married",
        "Dependents",
        "Education",
        "Self_Employed",
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
        "Credit_History",
        "Property_Area",
    ]
    data = {
        "Gender": payload.get("gender", "Male"),
        "Married": payload.get("married", "No"),
        "Dependents": payload.get("dependents", "0"),
        "Education": payload.get("education", "Graduate"),
        "Self_Employed": payload.get("self_employed", "No"),
        "ApplicantIncome": float(payload.get("applicant_income", 0)),
        "CoapplicantIncome": float(payload.get("coapplicant_income", 0)),
        "LoanAmount": float(payload.get("loan_amount", 0)),
        "Loan_Amount_Term": float(payload.get("loan_amount_term", 0)),
        "Credit_History": float(payload.get("credit_history", 0)),
        "Property_Area": payload.get("property_area", "Urban"),
    }
    frame = pd.DataFrame([data], columns=feature_names)
    return frame


def predict_from_form(payload):
    """Return a prediction dictionary for the supplied form payload."""
    artifact = load_model_artifacts()
    frame = build_feature_frame(payload)
    prediction = artifact["model"].predict(frame)[0]
    probability = float(artifact["model"].predict_proba(frame)[0, 1])
    confidence = round(probability * 100, 2)
    risk = "Low" if prediction == "Y" else "High"
    if prediction == "Y":
        reason = "Healthy financial profile and strong credit history."
    else:
        reason = "Credit history or income profile indicates elevated risk."
    return {
        "prediction": prediction,
        "confidence": confidence,
        "probability": round(probability * 100, 2),
        "risk_level": risk,
        "reason": reason,
    }
