"""Point d'entrée FastAPI pour le service de prédiction du churn."""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.auth import require_api_key
from api.inference import ModelState, load_verified_model
from api.metrics import (
    PREDICTIONS_TOTAL,
    REQUEST_DURATION_SECONDS,
    REQUESTS_TOTAL,
    update_model_info,
)
from api.schemas import CustomerFeatures, PredictionResponse
from src.predict import predict_single

APP_VERSION = os.environ.get("CHURN_APP_VERSION", "1.0.0")


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Charge et vérifie le modèle une seule fois au démarrage."""
    state = load_verified_model()
    application.state.model = state
    if state.ready:
        update_model_info(state.model_name, state.model_version)
    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    version=APP_VERSION,
    lifespan=lifespan,
)


@app.middleware("http")
async def record_prometheus_metrics(request: Request, call_next):
    """Enregistre latence et volume de requêtes sans logger de données client."""
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - start
        endpoint = request.url.path
        REQUEST_DURATION_SECONDS.labels(endpoint=endpoint).observe(elapsed)
        REQUESTS_TOTAL.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(status_code),
        ).inc()


def _get_model_state(request: Request) -> ModelState:
    state = getattr(request.app.state, "model", None)
    if state is None:
        return ModelState(error="Model state not initialized.")
    return state


@app.get("/health")
def health() -> dict[str, str]:
    """Vérifie que le processus FastAPI répond."""
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict[str, str]:
    """Retourne 503 tant que le modèle n'est pas chargé et vérifié."""
    state = _get_model_state(request)
    if not state.ready or state.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=state.error or "Model is not ready.",
        )
    return {
        "status": "ready",
        "model_name": state.model_name,
        "model_version": state.model_version,
    }


@app.get("/version")
def version(request: Request) -> dict[str, str]:
    """Retourne la version de l'application et du modèle."""
    state = _get_model_state(request)
    return {
        "app_version": APP_VERSION,
        "model_name": state.model_name,
        "model_version": state.model_version,
        "model_sha256_prefix": state.model_sha256[:12] if state.model_sha256 else "",
    }


@app.get("/metrics")
def metrics() -> Response:
    """Expose les métriques au format Prometheus."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, dependencies=[Depends(require_api_key)])
def predict(payload: CustomerFeatures, request: Request) -> PredictionResponse:
    """Exécute la prédiction sur un profil client validé par Pydantic."""
    state = _get_model_state(request)
    if not state.ready or state.pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=state.error or "Model is not ready.",
        )

    result = predict_single(state.pipeline, payload.model_dump())
    predicted_label = "churn" if result["churn_prediction"] == 1 else "no_churn"
    PREDICTIONS_TOTAL.labels(predicted_class=predicted_label).inc()

    return PredictionResponse(
        churn_probability=result["churn_probability"],
        churn_prediction=result["churn_prediction"],
        label=result["label"],
        model_name=state.model_name,
        model_version=state.model_version,
    )
