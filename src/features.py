"""Shared feature definitions for the churn model.

Used by both the training code (Azure ML) and the API, so the columns the
model is trained on are always the columns the API sends to it.
"""
import pandas as pd

TARGET = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Kaggle/IBM Telco churn data.

    - TotalCharges is stored as text and is blank for brand-new customers
      (tenure 0); convert it to a number and fill blanks with 0.
    - Map the Yes/No target to 1/0.
    - Drop duplicate rows.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    if TARGET in df.columns and df[TARGET].dtype == object:
        df[TARGET] = (df[TARGET].str.strip() == "Yes").astype(int)
    df = df.drop_duplicates()
    return df
