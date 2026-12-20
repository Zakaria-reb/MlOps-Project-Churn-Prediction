"""Tests HTTP de l'API FastAPI via TestClient (positifs, sécurité, erreurs)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from api.main import app
from src.features import build_pipeline
from src.predict import predict_single
from src.preprocess import TARGET_COL, load_and_clean
from tests.conftest import make_valid_df

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "contracts" / "sample_request.json"


def _write_temp_model_and_manifest(tmp_path: Path) -> tuple[Path, Path]:
    """Entraîne un mini pipeline V0 synthétique et écrit un manifeste SHA-256 valide."""
    raw_csv = tmp_path / "raw_churn.csv"
    make_valid_df(n=120, seed=7).to_csv(raw_csv, index=False)
    df = load_and_clean(str(raw_csv))
    X = df.drop(columns=[TARGET_COL, "SeniorCitizen"])
    y = df[TARGET_COL]

    pipeline = build_pipeline(LogisticRegression(max_iter=200, random_state=7))
    pipeline.fit(X, y)

    model_path = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_path)
    sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()

    manifest_path = tmp_path / "model_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_version": "1.0.0",
                "model_name": "churn-model",
                "mlflow_model_version": "1",
                "sha256": sha256,
            }
        ),
        encoding="utf-8",
    )
    return model_path, manifest_path


@pytest.fixture
def sample_payload() -> dict:
    return json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def ready_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model_path, manifest_path = _write_temp_model_and_manifest(tmp_path)
    monkeypatch.setenv("CHURN_MODEL_PATH", str(model_path))
    monkeypatch.setenv("CHURN_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setenv("CHURN_API_KEY", "test-secret-key")
    with TestClient(app) as client:
        yield client, model_path


def test_health_and_ready_ok(ready_client):
    client, _ = ready_client
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_ready = client.get("/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["status"] == "ready"

    r_version = client.get("/version")
    assert r_version.status_code == 200
    assert r_version.json()["model_name"] == "churn-model"


def test_predict_valid_request_coherent_with_v0(ready_client, sample_payload):
    client, model_path = ready_client
    pipeline = joblib.load(model_path)
    expected = predict_single(pipeline, sample_payload)

    resp = client.post(
        "/predict",
        json=sample_payload,
        headers={"X-API-Key": "test-secret-key"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["churn_probability"] == expected["churn_probability"]
    assert body["churn_prediction"] == expected["churn_prediction"]
    assert body["label"] == expected["label"]
    assert body["model_name"] == "churn-model"
    assert body["model_version"] == "1"


def test_predict_requires_valid_api_key(ready_client, sample_payload):
    client, _ = ready_client
    assert client.post("/predict", json=sample_payload).status_code == 401
    assert (
        client.post(
            "/predict",
            json=sample_payload,
            headers={"X-API-Key": "wrong-key"},
        ).status_code
        == 401
    )


def test_predict_rejects_invalid_and_extra_fields(ready_client, sample_payload):
    client, _ = ready_client

    bad_category = {**sample_payload, "Contract": "Lifetime"}
    assert (
        client.post(
            "/predict",
            json=bad_category,
            headers={"X-API-Key": "test-secret-key"},
        ).status_code
        == 422
    )

    extra_field = {**sample_payload, "unexpected": 123}
    assert (
        client.post(
            "/predict",
            json=extra_field,
            headers={"X-API-Key": "test-secret-key"},
        ).status_code
        == 422
    )

    negative_tenure = {**sample_payload, "tenure": -5}
    assert (
        client.post(
            "/predict",
            json=negative_tenure,
            headers={"X-API-Key": "test-secret-key"},
        ).status_code
        == 422
    )


def test_metrics_endpoint_exposes_prometheus_counters(ready_client, sample_payload):
    client, _ = ready_client
    client.post(
        "/predict",
        json=sample_payload,
        headers={"X-API-Key": "test-secret-key"},
    )
    resp = client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "churn_requests_total" in text
    assert "churn_request_duration_seconds" in text
    assert "churn_predictions_total" in text


def test_tampered_model_refused_returns_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_payload: dict
):
    model_path, manifest_path = _write_temp_model_and_manifest(tmp_path)
    # Altérer le fichier modèle après la signature du manifeste
    model_path.write_bytes(model_path.read_bytes() + b"tampered")

    monkeypatch.setenv("CHURN_MODEL_PATH", str(model_path))
    monkeypatch.setenv("CHURN_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setenv("CHURN_API_KEY", "test-secret-key")

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert (
            client.post(
                "/predict",
                json=sample_payload,
                headers={"X-API-Key": "test-secret-key"},
            ).status_code
            == 503
        )
