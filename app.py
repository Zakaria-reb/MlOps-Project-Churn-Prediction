"""Interface Streamlit connectée à l'API FastAPI de prédiction du churn."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import streamlit as st


# Configuration de l'API
API_URL = os.environ.get(
    "CHURN_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

API_KEY = os.environ.get("CHURN_API_KEY", "")


# Configuration de la page
st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📡",
    layout="wide",
)


def call_predict_api(customer: dict) -> dict:
    """Envoie les caractéristiques du client à l'API sécurisée."""

    if not API_KEY:
        raise RuntimeError(
            "Variable d'environnement CHURN_API_KEY non définie."
        )

    response = httpx.post(
        f"{API_URL}/predict",
        json=customer,
        headers={"X-API-Key": API_KEY},
        timeout=10.0,
    )

    if response.status_code != 200:
        try:
            detail = response.json().get(
                "detail", response.text
            )
        except (ValueError, AttributeError):
            detail = response.text or response.reason_phrase

        raise RuntimeError(
            f"Erreur API ({response.status_code}): {detail}"
        )

    return response.json()


# Saisie des caractéristiques du client
st.sidebar.header("Customer Details")

with st.sidebar:

    st.subheader("Demographics")

    gender = st.selectbox(
        "Gender", ["Male", "Female"], index=0
    )
    partner = st.selectbox(
        "Partner", ["Yes", "No"], index=1
    )
    dependents = st.selectbox(
        "Dependents", ["Yes", "No"], index=1
    )

    st.subheader("Services")

    phone_service = st.selectbox(
        "Phone Service", ["Yes", "No"], index=0
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"],
        index=1,
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"],
        index=1,
    )

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"],
        index=1,
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"],
        index=1,
    )

    device_protect = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"],
        index=1,
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"],
        index=1,
    )

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"],
        index=1,
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"],
        index=1,
    )

    st.subheader("Account")

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"],
        index=0,
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"],
        index=0,
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        index=0,
    )

    tenure = st.slider(
        "Tenure (months)", 0, 72, 12
    )

    monthly_charges = st.slider(
        "Monthly Charges ($)",
        18.0,
        120.0,
        70.0,
        step=0.5,
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=float(tenure * monthly_charges),
    )


# Construction de la requête client
customer = {
    "gender": gender,
    "Partner": partner,
    "Dependents": dependents,
    "PhoneService": phone_service,
    "MultipleLines": multiple_lines,
    "InternetService": internet,
    "OnlineSecurity": online_security,
    "OnlineBackup": online_backup,
    "DeviceProtection": device_protect,
    "TechSupport": tech_support,
    "StreamingTV": streaming_tv,
    "StreamingMovies": streaming_movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "tenure": tenure,
    "MonthlyCharges": monthly_charges,
    "TotalCharges": total_charges,
}


# Interface principale
st.title("📡 Telco Churn Predictor")

st.caption(
    "Prédiction en temps réel via l'API FastAPI sécurisée."
)


# Appel de l'API
try:
    result = call_predict_api(customer)

except Exception as exc:
    st.error(
        f"Impossible d'obtenir une prédiction : {exc}"
    )
    st.stop()


# Affichage des résultats
prob = result["churn_probability"]
label = result["label"]

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Churn Probability",
    f"{prob:.1%}",
)

col2.metric(
    "Risk Level",
    label,
)

col3.metric(
    "Prediction",
    "Will Churn"
    if result["churn_prediction"]
    else "Will Stay",
)

col4.metric(
    "Model",
    f"{result['model_name']} v{result['model_version']}",
)


# Indication visuelle du niveau de risque
colour = {
    "Low Risk": "🟢",
    "Medium Risk": "🟡",
    "High Risk": "🔴",
}

st.markdown(
    f"### {colour.get(label, '')} {label}"
)

st.progress(float(prob))

st.divider()


# Visualisations globales d'explicabilité disponibles
with st.expander(
    "Global feature importance (test set)",
    expanded=False,
):

    plots_dir = (
        Path(__file__).resolve().parent
        / "models"
        / "plots"
    )

    shap_bar = plots_dir / "shap_bar.png"
    shap_summary = plots_dir / "shap_summary.png"

    if shap_bar.exists():
        st.image(
            str(shap_bar),
            caption="Mean absolute SHAP values",
        )

    if shap_summary.exists():
        st.image(
            str(shap_summary),
            caption="SHAP beeswarm summary",
        )

    if not shap_bar.exists() and not shap_summary.exists():
        st.info(
            "Global SHAP plots are not available."
        )