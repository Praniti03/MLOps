"""
API tests using FastAPI's TestClient (no running server needed).

Run from the lab folder:  python -m pytest -v
"""
import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import train  # noqa: E402
from schemas import EXAMPLE_BENIGN, EXAMPLE_MALIGNANT  # noqa: E402

# Dataset row 31: truly malignant, but the depth-4 tree gives P(malignant) = 0.8333
BORDERLINE = {
    "mean_radius": 11.84, "mean_texture": 18.7, "mean_perimeter": 77.93, "mean_area": 440.6,
    "mean_smoothness": 0.1109, "mean_compactness": 0.1516, "mean_concavity": 0.1218,
    "mean_concave_points": 0.05182, "mean_symmetry": 0.2301, "mean_fractal_dimension": 0.07799,
}


def make_client(model_dir, monkeypatch, api_key=None):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    if api_key:
        monkeypatch.setenv("API_KEY", api_key)
    else:
        monkeypatch.delenv("API_KEY", raising=False)
    import main  # lifespan reads the env vars when the TestClient starts
    return TestClient(main.app)


@pytest.fixture
def trained_dir(tmp_path):
    train.train_and_save(str(tmp_path))
    return tmp_path


def test_health_and_ready(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        assert client.get("/").json() == {"status": "healthy"}
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 200 and ready.json()["model_loaded"] is True


def test_predict_malignant_and_benign(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        r = client.post("/v1/predict", json=EXAMPLE_MALIGNANT)
        assert r.status_code == 200
        assert r.json()["prediction"]["diagnosis"] == "malignant"
        assert "X-Request-ID" in r.headers and "X-Process-Time-ms" in r.headers
        b = client.post("/v1/predict", json=EXAMPLE_BENIGN).json()["prediction"]
        assert b["diagnosis"] == "benign" and b["malignant_probability"] < 0.5


def test_threshold_changes_decision(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        default = client.post("/v1/predict", json=BORDERLINE).json()["prediction"]
        strict = client.post("/v1/predict?threshold=0.9", json=BORDERLINE).json()["prediction"]
        assert default["diagnosis"] == "malignant"
        assert strict["diagnosis"] == "benign"
        assert client.post("/v1/predict?threshold=1.5", json=BORDERLINE).status_code == 422


def test_batch(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        r = client.post("/v1/predict/batch", json={"instances": [EXAMPLE_MALIGNANT, EXAMPLE_BENIGN]})
        assert r.status_code == 200
        body = r.json()
        assert [p["diagnosis"] for p in body["predictions"]] == ["malignant", "benign"]
        assert body["malignant_count"] == 1


def test_validation_errors(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        r = client.post("/v1/predict", json={**EXAMPLE_MALIGNANT, "mean_radius": -5})
        assert r.status_code == 422
        assert r.json()["error"] == "validation_error"
        assert r.json()["details"][0]["field"] == "mean_radius"
        missing = {k: v for k, v in EXAMPLE_MALIGNANT.items() if k != "mean_area"}
        assert client.post("/v1/predict", json=missing).status_code == 422
        assert client.post("/v1/predict/batch", json={"instances": []}).status_code == 422


def test_legacy_endpoint_still_works(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        assert client.post("/predict", json=EXAMPLE_MALIGNANT).json() == {"response": 0}


def test_model_info_and_reload(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch) as client:
        info = client.get("/v1/model/info").json()
        assert info["max_depth"] == 4 and info["test_accuracy"] > 0.9
        train.train_and_save(str(trained_dir), max_depth=1)
        assert client.post("/v1/model/reload").status_code == 200
        assert client.get("/v1/model/info").json()["max_depth"] == 1


def test_not_ready_without_model(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as client:
        assert client.get("/ready").status_code == 503
        r = client.post("/v1/predict", json=EXAMPLE_MALIGNANT)
        assert r.status_code == 503 and r.json()["error"] == "model_not_loaded"


def test_api_key(trained_dir, monkeypatch):
    with make_client(trained_dir, monkeypatch, api_key="secret123") as client:
        assert client.post("/v1/predict", json=EXAMPLE_MALIGNANT).status_code == 401
        ok = client.post("/v1/predict", json=EXAMPLE_MALIGNANT, headers={"X-API-Key": "secret123"})
        assert ok.status_code == 200
        assert client.get("/health").status_code == 200  # health stays open
