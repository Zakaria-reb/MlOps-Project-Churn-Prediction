import hashlib
import json
from pathlib import Path

import pytest

from src.data_validation import load_schema
from src.preprocess import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED = ROOT / "data" / "processed"


def test_schema_features_match_model_features():
    schema = load_schema()
    features = {c for c, m in schema["columns"].items() if m["role"] == "feature"}
    assert features == set(NUMERIC_COLS + CATEGORICAL_COLS)


def test_only_seniorcitizen_is_ignored_by_v0():
    roles = {c: m["role"] for c, m in load_schema()["columns"].items()}
    assert [c for c, r in roles.items() if r == "ignored_by_v0"] == ["SeniorCitizen"]


def test_target_and_id_not_in_schema_features():
    cols = load_schema()["columns"]
    assert TARGET_COL not in cols
    assert cols["customerID"]["role"] == "id"


@pytest.mark.skipif(not (PROCESSED / "train.csv").exists(), reason="pipeline non exécuté")
@pytest.mark.parametrize("name", ["train", "test", "ct_reserve"])
def test_processed_files_have_no_identifier(name):
    import pandas as pd

    cols = pd.read_csv(PROCESSED / f"{name}.csv", nrows=1).columns
    assert "customerID" not in cols and TARGET_COL in cols


@pytest.mark.skipif(not RAW.exists(), reason="dataset absent (dvc pull)")
def test_dataset_matches_reference_fingerprint():
    ref = json.loads((ROOT / "contracts" / "dataset_provenance.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == ref["sha256"]
