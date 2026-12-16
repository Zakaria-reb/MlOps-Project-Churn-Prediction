"""Tests des sorties du pipeline. Ignorés si le pipeline n'a pas encore été exécuté."""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

from scripts.ml.evaluate import compute_metrics

ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "metrics" / "metrics.json"
MODEL = ROOT / "models" / "model.joblib"
SAMPLE = ROOT / "contracts" / "sample_request.json"
REQUIRED = {"f1", "recall", "roc_auc", "dataset_version", "git_sha", "protocol"}


def test_compute_metrics_perfect_classifier():
    y = pd.Series([0, 0, 1, 1])
    m = compute_metrics(y, pd.Series([0.1, 0.2, 0.8, 0.9]).to_numpy(), 0.5)
    assert m["f1"] == 1.0 and m["recall"] == 1.0 and m["roc_auc"] == 1.0


@pytest.mark.skipif(not METRICS.exists(), reason="pipeline non exécuté")
def test_metrics_json_complete_and_finite():
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    assert REQUIRED <= set(m)
    for k in ("f1", "recall", "roc_auc"):
        assert isinstance(m[k], float) and math.isfinite(m[k]) and 0 <= m[k] <= 1


@pytest.mark.skipif(not MODEL.exists(), reason="pipeline non exécuté")
def test_model_accepts_common_sample_request():
    pipeline = joblib.load(MODEL)  # modèle produit localement : source de confiance
    request = json.loads(SAMPLE.read_text(encoding="utf-8"))
    prob = pipeline.predict_proba(pd.DataFrame([request]))[0, 1]
    assert 0.0 <= prob <= 1.0
