"""Churn prediction API for TelcoNova (fictional telecom provider).

Endpoints
---------
GET  /health              liveness/readiness probe for Kubernetes
GET  /model               which model is running and how good it is
POST /predict             score one customer (call-center / CRM screen)
POST /predict/batch       score many customers as JSON (nightly CRM job)
POST /predict/csv         score a CSV export (marketing team upload)
GET  /predictions         history of stored predictions (PostgreSQL)
GET  /predictions/stats   aggregate numbers for a dashboard
"""
import io
import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .db import PredictionRecord, SessionLocal, init_db
from .model import ChurnModel
from .schemas import BatchRequest, BatchResponse, Customer, Prediction, StoredPrediction

# API version: bumped by hand when the API contract changes (semantic versioning).
# GIT_SHA is the commit the image was built from (Docker build argument).
API_VERSION = "1.1.0"
GIT_SHA = os.getenv("GIT_SHA", "local")

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = ChurnModel()
    init_db()
    yield
    state.clear()


app = FastAPI(
    title="TelcoNova Churn Prediction API",
    description="Predicts which customers are likely to cancel their subscription. "
    "Model trained with an Azure Machine Learning pipeline.",
    version=API_VERSION,
    lifespan=lifespan,
)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def score_and_store(customers: list[Customer], source: str, db: Session) -> list[Prediction]:
    rows = [c.model_dump(exclude={"customer_id"}) for c in customers]
    results = state["model"].predict(rows)
    predictions = []
    for customer, features, result in zip(customers, rows, results):
        db.add(PredictionRecord(customer_id=customer.customer_id, source=source,
                                features=features, **result))
        predictions.append(Prediction(customer_id=customer.customer_id, **result))
    db.commit()
    return predictions


@app.get("/health", tags=["ops"])
def health():
    model = state.get("model")
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "api_version": API_VERSION,
        "git_sha": GIT_SHA,
        "model_version": model.version if model else None,
    }


@app.get("/model", tags=["ops"])
def model_info():
    model = state["model"]
    return {"version": model.version, "api_version": API_VERSION, "git_sha": GIT_SHA,
            "threshold": model.threshold, **model.info}


@app.post("/predict", response_model=Prediction, tags=["predict"])
def predict(customer: Customer, db: Session = Depends(get_db)):
    return score_and_store([customer], "single", db)[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["predict"])
def predict_batch(request: BatchRequest, db: Session = Depends(get_db)):
    predictions = score_and_store(request.customers, "batch", db)
    return BatchResponse(
        count=len(predictions),
        high_risk=sum(p.risk_level == "high" for p in predictions),
        predictions=predictions,
    )


@app.post("/predict/csv", response_model=BatchResponse, tags=["predict"])
async def predict_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Upload a CRM export with the same columns as the Kaggle dataset."""
    try:
        frame = pd.read_csv(io.BytesIO(await file.read()))
    except Exception as exc:
        raise HTTPException(400, f"Could not read CSV: {exc}") from exc
    frame = frame.rename(columns={"customerID": "customer_id"})
    frame["TotalCharges"] = pd.to_numeric(frame.get("TotalCharges"), errors="coerce").fillna(0.0)
    try:
        customers = [Customer(**row) for row in frame.to_dict(orient="records")]
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False)) from exc
    if not customers:
        raise HTTPException(400, "CSV contains no rows")
    predictions = score_and_store(customers, "csv", db)
    return BatchResponse(
        count=len(predictions),
        high_risk=sum(p.risk_level == "high" for p in predictions),
        predictions=predictions,
    )


@app.get("/predictions", response_model=list[StoredPrediction], tags=["history"])
def list_predictions(
    limit: int = Query(50, ge=1, le=1000),
    customer_id: str | None = None,
    risk_level: str | None = None,
    db: Session = Depends(get_db),
):
    query = select(PredictionRecord).order_by(PredictionRecord.id.desc()).limit(limit)
    if customer_id:
        query = query.where(PredictionRecord.customer_id == customer_id)
    if risk_level:
        query = query.where(PredictionRecord.risk_level == risk_level)
    return [StoredPrediction.model_validate(r, from_attributes=True)
            for r in db.scalars(query)]


@app.get("/predictions/stats", tags=["history"])
def prediction_stats(db: Session = Depends(get_db)):
    total = db.scalar(select(func.count(PredictionRecord.id))) or 0
    by_risk = dict(db.execute(select(PredictionRecord.risk_level,
                                     func.count(PredictionRecord.id))
                              .group_by(PredictionRecord.risk_level)).all())
    avg = db.scalar(select(func.avg(PredictionRecord.churn_probability)))
    return {
        "total_predictions": total,
        "by_risk_level": {k: by_risk.get(k, 0) for k in ("low", "medium", "high")},
        "average_churn_probability": round(avg, 4) if avg is not None else None,
    }
