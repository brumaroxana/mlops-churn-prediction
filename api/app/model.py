"""Loads the model trained in Azure ML and turns customers into predictions."""
import json
import os
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "local")

FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod",
]


def risk_level(probability: float) -> str:
    if probability >= 0.6:
        return "high"
    if probability >= 0.3:
        return "medium"
    return "low"


class ChurnModel:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.pipeline = joblib.load(model_dir / "model.joblib")
        info_file = model_dir / "model_info.json"
        self.info = json.loads(info_file.read_text()) if info_file.exists() else {}
        self.threshold = float(self.info.get("threshold", 0.5))
        version_file = model_dir / "VERSION"  # written by scripts/azure_train.sh
        self.version = (version_file.read_text().strip() if version_file.exists()
                        else MODEL_VERSION)

    def predict(self, rows: list[dict]) -> list[dict]:
        frame = pd.DataFrame(rows)[FEATURES]
        probabilities = self.pipeline.predict_proba(frame)[:, 1]
        return [
            {
                "churn_probability": round(float(p), 4),
                "will_churn": bool(p >= self.threshold),
                "risk_level": risk_level(float(p)),
                "model_version": self.version,
            }
            for p in probabilities
        ]
