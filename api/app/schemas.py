from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
YesNoService = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    """One customer as stored in the CRM. Field names match the training data."""

    customer_id: Optional[str] = Field(None, description="CRM id, stored with the prediction")
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(..., ge=0, le=120, description="Months the customer has been with us")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoService
    OnlineBackup: YesNoService
    DeviceProtection: YesNoService
    TechSupport: YesNoService
    StreamingTV: YesNoService
    StreamingMovies: YesNoService
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(..., ge=0)
    TotalCharges: float = Field(..., ge=0)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customer_id": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        }
    )


class Prediction(BaseModel):
    customer_id: Optional[str]
    churn_probability: float
    will_churn: bool
    risk_level: Literal["low", "medium", "high"]
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=5000)


class BatchResponse(BaseModel):
    count: int
    high_risk: int
    predictions: list[Prediction]


class StoredPrediction(Prediction):
    id: int
    created_at: datetime
    source: str
