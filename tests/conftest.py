import numpy as np
import pandas as pd
import pytest


def make_valid_df(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """DataFrame synthétique conforme à contracts/schema.json (aucune donnée réelle)."""
    rng = np.random.default_rng(seed)
    phone = rng.choice(["Yes", "No"], n, p=[0.9, 0.1])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n)
    tenure = rng.integers(1, 73, n)
    tenure[:5] = 0  # quelques nouveaux clients, comme dans les vraies données
    monthly = rng.uniform(18, 119, n).round(2)
    def addon():
        return np.where(
            internet == "No",
            "No internet service",
            rng.choice(["Yes", "No"], n),
        )
    total = (tenure * monthly).round(2).astype(str)
    total = np.where(tenure == 0, " ", total)
    return pd.DataFrame({
        "customerID": [f"{i:04d}-TEST" for i in range(n)],
        "gender": rng.choice(["Female", "Male"], n),
        "SeniorCitizen": rng.integers(0, 2, n),
        "Partner": rng.choice(["Yes", "No"], n),
        "Dependents": rng.choice(["Yes", "No"], n),
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": np.where(phone == "No", "No phone service", rng.choice(["Yes", "No"], n)),
        "InternetService": internet,
        "OnlineSecurity": addon(), "OnlineBackup": addon(), "DeviceProtection": addon(),
        "TechSupport": addon(), "StreamingTV": addon(), "StreamingMovies": addon(),
        "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": rng.choice(["Yes", "No"], n),
        "PaymentMethod": rng.choice(["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"], n),
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": rng.choice(["Yes", "No"], n, p=[0.27, 0.73]),
    })


@pytest.fixture
def valid_df() -> pd.DataFrame:
    return make_valid_df()
