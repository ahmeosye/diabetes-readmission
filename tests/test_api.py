"""Software-behavior tests: FastAPI endpoints via TestClient."""

import time

import pytest
from fastapi.testclient import TestClient

from api.main import app


VALID_PAYLOAD = {
    "race": "Caucasian",
    "gender": "Male",
    "age": "[50-60)",
    "admission_type_id": 1,
    "discharge_disposition_id": 1,
    "admission_source_id": 7,
    "time_in_hospital": 3,
    "num_lab_procedures": 40,
    "num_procedures": 1,
    "num_medications": 15,
    "number_outpatient": 0,
    "number_emergency": 0,
    "number_inpatient": 0,
    "number_diagnoses": 9,
    "medical_specialty": None,
    "max_glu_serum": "None",
    "A1Cresult": "None",
    "diag_1": "250.01",
    "diag_2": "401",
    "diag_3": None,
    "metformin": "Steady",
    "repaglinide": "No",
    "nateglinide": "No",
    "chlorpropamide": "No",
    "glimepiride": "No",
    "acetohexamide": "No",
    "glipizide": "No",
    "glyburide": "No",
    "tolbutamide": "No",
    "pioglitazone": "No",
    "rosiglitazone": "No",
    "acarbose": "No",
    "miglitol": "No",
    "troglitazone": "No",
    "tolazamide": "No",
    "insulin": "Steady",
    "glyburide-metformin": "No",
    "glipizide-metformin": "No",
    "glimepiride-pioglitazone": "No",
    "metformin-rosiglitazone": "No",
    "metformin-pioglitazone": "No",
    "change": "Ch",
    "diabetesMed": "Yes",
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


class TestHealthEndpoints:
    def test_healthz_returns_200(self, client):
        resp = client.get("/healthz")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    def test_readyz_returns_200_when_model_loaded(self, client):
        resp = client.get("/readyz")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert "model_version" in data

    def test_version_returns_expected_shape(self, client):
        resp = client.get("/version")
        assert resp.status_code == 200
        data = resp.json()
        assert "model_version" in data
        assert "git_sha" in data
        assert "training_timestamp" in data
        assert "threshold" in data


class TestPredictEndpoint:
    def test_valid_request_returns_200(self, client):
        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        data = resp.json()
        assert data["prediction"] in (0, 1)
        assert 0.0 <= data["probability"] <= 1.0
        assert "model_version" in data
        assert "threshold" in data

    def test_missing_required_field_returns_422(self, client):
        bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "gender"}
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_invalid_type_returns_422(self, client):
        bad = {**VALID_PAYLOAD, "time_in_hospital": "three"}
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_out_of_range_returns_422(self, client):
        bad = {**VALID_PAYLOAD, "time_in_hospital": 999}
        resp = client.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_prediction_is_binary(self, client):
        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        assert resp.json()["prediction"] in (0, 1)

    def test_probability_is_in_unit_interval(self, client):
        resp = client.post("/predict", json=VALID_PAYLOAD)
        assert resp.status_code == 200
        prob = resp.json()["probability"]
        assert 0.0 <= prob <= 1.0

    def test_latency_p95_under_250ms(self, client):
        """p95 single-record inference latency should be < 250ms (local CPU)."""
        latencies = []
        for _ in range(100):
            t0 = time.perf_counter()
            resp = client.post("/predict", json=VALID_PAYLOAD)
            latencies.append(time.perf_counter() - t0)
            assert resp.status_code == 200

        latencies.sort()
        p95 = latencies[int(0.95 * len(latencies))]
        p95_ms = p95 * 1000
        print(f"\nLatency p95: {p95_ms:.1f}ms (over {len(latencies)} requests)")
        assert p95_ms < 250, f"p95 latency {p95_ms:.1f}ms exceeds 250ms SLA"
