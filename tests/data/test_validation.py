import subprocess
import sys
from pathlib import Path

import pytest

from src.data_validation import load_schema, validate_dataframe

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def schema():
    return load_schema()


def errors_of(df, schema):
    r = validate_dataframe(df, schema)
    return r["status"], " | ".join(r["errors"])


def test_valid_dataset_passes(valid_df, schema):
    status, errs = errors_of(valid_df, schema)
    assert status == "passed", errs


def test_missing_column_rejected(valid_df, schema):
    status, errs = errors_of(valid_df.drop(columns=["Contract"]), schema)
    assert status == "failed" and "colonnes manquantes" in errs


def test_unexpected_column_rejected(valid_df, schema):
    valid_df["Leak"] = 1
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "inattendues" in errs


def test_out_of_range_tenure_rejected(valid_df, schema):
    valid_df.loc[3, "tenure"] = 999
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "tenure" in errs and "hors plage" in errs


def test_negative_monthly_charges_rejected(valid_df, schema):
    valid_df.loc[5, "MonthlyCharges"] = -10.0
    assert errors_of(valid_df, schema)[0] == "failed"


def test_inconsistent_label_rejected(valid_df, schema):
    valid_df.loc[0, "Churn"] = "Maybe"
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "Churn" in errs


def test_unknown_category_rejected(valid_df, schema):
    valid_df.loc[1, "Contract"] = "Five year"
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "Contract" in errs


def test_non_numeric_total_charges_rejected(valid_df, schema):
    valid_df.loc[10, "TotalCharges"] = "abc"
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "TotalCharges" in errs


def test_blank_total_charges_with_tenure_rejected(valid_df, schema):
    i = valid_df.index[valid_df["tenure"] > 0][0]
    valid_df.loc[i, "TotalCharges"] = " "
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "tenure" in errs


def test_duplicate_customer_id_rejected(valid_df, schema):
    valid_df.loc[1, "customerID"] = valid_df.loc[0, "customerID"]
    assert errors_of(valid_df, schema)[0] == "failed"


def test_business_incoherence_rejected(valid_df, schema):
    i = valid_df.index[valid_df["PhoneService"] == "No"][0]
    valid_df.loc[i, "MultipleLines"] = "Yes"
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "PhoneService" in errs


def test_missing_values_rejected(valid_df, schema):
    valid_df.loc[2, "gender"] = None
    assert errors_of(valid_df, schema)[0] == "failed"


def test_degenerate_target_rate_rejected(valid_df, schema):
    valid_df["Churn"] = "No"
    status, errs = errors_of(valid_df, schema)
    assert status == "failed" and "taux de churn" in errs


def test_too_few_rows_rejected(valid_df, schema):
    assert errors_of(valid_df.head(100), schema)[0] == "failed"


def test_cli_exit_code_nonzero_on_invalid_csv(valid_df, tmp_path):
    bad = valid_df.drop(columns=["Contract"])
    csv = tmp_path / "bad.csv"
    bad.to_csv(csv, index=False)
    r = subprocess.run(
        [sys.executable, "-m", "scripts.ml.validate", "--input", str(csv),
         "--output", str(tmp_path / "out.csv"), "--report", str(tmp_path / "rep.json")],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert r.returncode != 0
    assert not (tmp_path / "out.csv").exists()
