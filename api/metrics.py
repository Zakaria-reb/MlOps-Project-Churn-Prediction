"""Métriques Prometheus exposées sur GET /metrics."""
from __future__ import annotations

from prometheus_client import Counter, Histogram, Info

REQUESTS_TOTAL = Counter(
    "churn_requests_total",
    "Nombre total de requêtes HTTP reçues par l'API",
    ["method", "endpoint", "status"],
)

REQUEST_DURATION_SECONDS = Histogram(
    "churn_request_duration_seconds",
    "Durée de traitement des requêtes HTTP en secondes",
    ["endpoint"],
)

PREDICTIONS_TOTAL = Counter(
    "churn_predictions_total",
    "Nombre total de prédictions par classe prédite",
    ["predicted_class"],
)

MODEL_INFO = Info(
    "churn_model",
    "Métadonnées du modèle chargé en mémoire",
)


def update_model_info(model_name: str, model_version: str) -> None:
    """Met à jour les métadonnées Prometheus du modèle sans données sensibles."""
    MODEL_INFO.info({"model_name": model_name, "model_version": model_version})
