import time

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from prometheus_client import (
    Counter,
    Histogram,
    Info,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

app = FastAPI(title="Churn Monitoring Mock API")

REQUESTS = Counter(
    "churn_requests_total",
    "Total prediction requests",
    ["status"],
)

LATENCY = Histogram(
    "churn_request_duration_seconds",
    "Prediction request duration",
)

PREDICTIONS = Counter(
    "churn_predictions_total",
    "Total predictions",
    ["prediction"],
)

MODEL_INFO = Info(
    "churn_model",
    "Current model information",
)

MODEL_INFO.info({"version": "mock-v0"})

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/ready")
def ready():
    return {"status": "ready"}

@app.get("/version")
def version():
    return {"model_version": "mock-v0"}

@app.post("/predict")
def predict(fail: bool = False):

    start = time.perf_counter()

    if fail:
        REQUESTS.labels(status="503").inc()
        LATENCY.observe(time.perf_counter() - start)

        return JSONResponse(
            status_code=503,
            content={"error": "Simulated failure"},
        )

    prediction = 1
    probability = 0.75

    PREDICTIONS.labels(prediction=str(prediction)).inc()
    REQUESTS.labels(status="200").inc()
    LATENCY.observe(time.perf_counter() - start)

    return {
        "prediction": prediction,
        "churn_probability": probability,
        "model_version": "mock-v0",
    }

@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )