import argparse
import hashlib
import json
import time

from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score,
    recall_score,
    precision_score,
    roc_auc_score,
    average_precision_score
)

from scripts.ml.train import build_model
from src.features import build_pipeline
from src.preprocess import TARGET_COL, NUMERIC_COLS


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/processed"


def load_params():
    with open(ROOT / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def file_sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def validate_dataset(df, name):

    required = {"customerID", TARGET_COL}

    if not required.issubset(df.columns):
        raise ValueError(f"{name}: missing required columns")

    if df.empty:
        raise ValueError(f"{name}: empty dataset")

    if df.isna().any().any():
        raise ValueError(f"{name}: missing values detected")

    if df["customerID"].duplicated().any():
        raise ValueError(f"{name}: duplicate customer IDs")

    if set(df[TARGET_COL].unique()) != {0, 1}:
        raise ValueError(f"{name}: invalid target values")

    numeric = df[NUMERIC_COLS].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError(f"{name}: invalid numerical values")

    print(f"[PASS] {name}: {len(df)} rows")


def check_data_leakage(train, reserve):

    # Lecture des identifiants du test uniquement.
    test_ids = pd.read_csv(
        DATA_DIR / "test.csv",
        usecols=["customerID"]
    )

    if test_ids["customerID"].isna().any():
        raise ValueError("Missing test customer IDs")

    if test_ids["customerID"].duplicated().any():
        raise ValueError("Duplicate test customer IDs")

    train_ids = set(train["customerID"])
    reserve_ids = set(reserve["customerID"])
    test_ids = set(test_ids["customerID"])

    if train_ids & reserve_ids:
        raise ValueError("Overlap: train / CT reserve")

    if train_ids & test_ids:
        raise ValueError("Overlap: train / test")

    if reserve_ids & test_ids:
        raise ValueError("Overlap: CT reserve / test")

    print("[PASS] No customer ID overlap detected")


def split_features(df):

    X = df.drop(columns=[TARGET_COL, "customerID"])
    y = df[TARGET_COL]

    return X, y


def train_pipeline(df, params):

    training = params["training"]

    model_name = training["model"]

    model = build_model(
        model_name,
        training["models"][model_name],
        training["seed"]
    )

    pipeline = build_pipeline(model)

    X, y = split_features(df)

    start = time.time()

    pipeline.fit(X, y)

    duration = time.time() - start

    return pipeline, duration


def evaluate_pipeline(pipeline, validation, threshold):

    X, y = split_features(validation)

    probabilities = pipeline.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return {
        "f1": float(f1_score(y, predictions)),
        "recall": float(recall_score(y, predictions)),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "avg_precision": float(
            average_precision_score(y, probabilities)
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        default=str(ROOT / "continuous_training/runs")
    )

    args = parser.parse_args()

    params = load_params()

    seed = params["training"]["seed"]
    threshold = params["evaluation"]["threshold"]

    train_path = DATA_DIR / "train.csv"
    reserve_path = DATA_DIR / "ct_reserve.csv"

    train = pd.read_csv(train_path)
    reserve = pd.read_csv(reserve_path)

    # Basic data validation
    validate_dataset(train, "Original train")
    validate_dataset(reserve, "CT reserve")

    if set(train.columns) != set(reserve.columns):
        raise ValueError("Train / CT schema mismatch")

    check_data_leakage(train, reserve)

    # Split the reserve into training and validation.
    ct_train, ct_validation = train_test_split(
        reserve,
        test_size=0.30,
        random_state=seed,
        stratify=reserve[TARGET_COL]
    )

    enriched_train = pd.concat(
        [train, ct_train],
        ignore_index=True
    )

    print("\n===== CT DATA SPLIT =====")
    print(f"Original train: {len(train)}")
    print(f"CT new training data: {len(ct_train)}")
    print(f"CT validation: {len(ct_validation)}")
    print(f"Enriched train: {len(enriched_train)}")

    # Local reference model
    print("\nTraining local reference model...")

    reference, reference_time = train_pipeline(
        train, params
    )

    reference_metrics = evaluate_pipeline(
        reference, ct_validation, threshold
    )

    # New challenger model
    print("\nTraining challenger model...")

    challenger, challenger_time = train_pipeline(
        enriched_train, params
    )

    challenger_metrics = evaluate_pipeline(
        challenger, ct_validation, threshold
    )

    # Metric differences
    delta = {
        name: challenger_metrics[name]
        - reference_metrics[name]
        for name in reference_metrics
    }

    # Separate output folder for each run
    run_id = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    output = Path(args.output) / run_id
    output.mkdir(parents=True, exist_ok=False)

    candidate_path = output / "model_candidate.joblib"

    joblib.dump(challenger, candidate_path)

    report = {
        "run_id": run_id,
        "model": params["training"]["model"],
        "seed": seed,
        "threshold": threshold,
        "reference_type": "local_retrained_reference",
        "n_reference_train": len(train),
        "n_ct_new_train": len(ct_train),
        "n_challenger_train": len(enriched_train),
        "n_ct_validation": len(ct_validation),
        "reference_train_seconds": reference_time,
        "challenger_train_seconds": challenger_time,
        "reference_metrics": reference_metrics,
        "challenger_metrics": challenger_metrics,
        "delta_metrics": delta,
        "train_sha256": file_sha256(train_path),
        "reserve_sha256": file_sha256(reserve_path),
        "candidate_sha256": file_sha256(candidate_path),
        "promotion_status": "NOT_EVALUATED_FOR_PROMOTION",
        "final_test_used_for_evaluation": False
    }

    report_path = output / "comparison.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n===== MODEL COMPARISON =====")

    for metric in reference_metrics:

        print(
            f"{metric:15s} "
            f"Reference: {reference_metrics[metric]:.4f} "
            f"Challenger: {challenger_metrics[metric]:.4f} "
            f"Delta: {delta[metric]:+.4f}"
        )

    print(f"\nCandidate model: {candidate_path}")
    print(f"Comparison report: {report_path}")
    print("\n[PASS] Continuous training completed")


if __name__ == "__main__":
    main()