import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application configuration."""

    SECRET_KEY = os.getenv("SECRET_KEY", "loan-default-prediction-secret")
    SQLALCHEMY_DATABASE_URI = os.getenv(
        "DATABASE_URL", f"sqlite:///{BASE_DIR / 'loan_default_prediction.db'}"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MODEL_PATH = BASE_DIR / "artifacts" / "best_model.joblib"
    METRICS_PATH = BASE_DIR / "artifacts" / "metrics.json"
    DATASET_PATH = BASE_DIR / "loan_prediction.csv"
    UPLOAD_FOLDER = BASE_DIR / "uploads"


class DevelopmentConfig(Config):
    DEBUG = True


class ProductionConfig(Config):
    DEBUG = False
