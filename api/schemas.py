"""Schémas Pydantic d'entrée et de sortie alignés sur contracts/schema.json."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Données brutes d'un client pour la prédiction de churn (contrat V0)."""

    model_config = ConfigDict(extra="forbid")

    gender: Literal["Female", "Male"]
    Partner: Literal["No", "Yes"]
    Dependents: Literal["No", "Yes"]
    tenure: int = Field(..., ge=0, le=120)
    PhoneService: Literal["No", "Yes"]
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["No", "No internet service", "Yes"]
    OnlineBackup: Literal["No", "No internet service", "Yes"]
    DeviceProtection: Literal["No", "No internet service", "Yes"]
    TechSupport: Literal["No", "No internet service", "Yes"]
    StreamingTV: Literal["No", "No internet service", "Yes"]
    StreamingMovies: Literal["No", "No internet service", "Yes"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["No", "Yes"]
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(..., ge=0.0, le=500.0, allow_inf_nan=False)
    TotalCharges: float = Field(..., ge=0.0, le=100000.0, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    """Réponse retournée par POST /predict."""

    churn_probability: float
    churn_prediction: Literal[0, 1]
    label: Literal["Low Risk", "Medium Risk", "High Risk"]
    model_name: str
    model_version: str
