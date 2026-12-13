"""API tests. Run after training a model into api/model (CI does this)."""
import io
import os
import tempfile

os.environ["DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.schemas import Customer  # noqa: E402

EXAMPLE = Customer.model_config["json_schema_extra"]["example"]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["api_version"] and body["git_sha"] and body["model_version"]


def test_model_info(client):
    body = client.get("/model").json()
    assert body["metrics"]["roc_auc"] > 0.75


def test_predict_single(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_level"] in {"low", "medium", "high"}
    assert body["customer_id"] == EXAMPLE["customer_id"]


def test_loyal_customer_is_low_risk(client):
    loyal = {**EXAMPLE, "customer_id": "loyal", "tenure": 72, "Contract": "Two year",
             "PaymentMethod": "Credit card (automatic)", "TotalCharges": 2150.0}
    risky = {**EXAMPLE, "customer_id": "risky", "InternetService": "Fiber optic",
             "MonthlyCharges": 95.0, "TotalCharges": 95.0}
    p_loyal = client.post("/predict", json=loyal).json()["churn_probability"]
    p_risky = client.post("/predict", json=risky).json()["churn_probability"]
    assert p_loyal < p_risky


def test_invalid_input_is_rejected(client):
    assert client.post("/predict", json={**EXAMPLE, "Contract": "Weekly"}).status_code == 422
    assert client.post("/predict", json={**EXAMPLE, "tenure": -1}).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [EXAMPLE, EXAMPLE]})
    assert r.status_code == 200
    assert r.json()["count"] == 2


def test_csv_upload(client):
    header = "customerID," + ",".join(k for k in EXAMPLE if k != "customer_id")
    row = "c-1," + ",".join(str(v) for k, v in EXAMPLE.items() if k != "customer_id")
    files = {"file": ("customers.csv", io.BytesIO(f"{header}\n{row}\n".encode()), "text/csv")}
    r = client.post("/predict/csv", files=files)
    assert r.status_code == 200, r.text
    assert r.json()["predictions"][0]["customer_id"] == "c-1"


def test_history_is_stored(client):
    history = client.get("/predictions", params={"customer_id": "c-1"}).json()
    assert len(history) >= 1 and history[0]["source"] == "csv"
    stats = client.get("/predictions/stats").json()
    assert stats["total_predictions"] >= 6
