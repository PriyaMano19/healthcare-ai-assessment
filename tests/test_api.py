from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


def test_prediction_endpoint():
    payload = {
        "pregnancies": 2,
        "glucose": 165,
        "blood_pressure": 85,
        "skin_thickness": 25,
        "insulin": 120,
        "bmi": 31.5,
        "diabetes_pedigree_function": 0.6,
        "age": 52
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=payload)

        assert response.status_code == 200
        assert response.json()["prediction"] in [0, 1]
        assert response.json()["risk_level"] in ["high", "low"]


def test_prediction_invalid_age():
    payload = {
        "pregnancies": 2,
        "glucose": 165,
        "blood_pressure": 85,
        "skin_thickness": 25,
        "insulin": 120,
        "bmi": 31.5,
        "diabetes_pedigree_function": 0.6,
        "age": -5
    }

    with TestClient(app) as client:
        response = client.post("/api/v1/predict", json=payload)

        assert response.status_code == 422