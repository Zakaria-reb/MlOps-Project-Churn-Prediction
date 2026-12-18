import argparse
import hashlib
import hmac
import json
import re

from pathlib import Path

import mlflow
from mlflow import MlflowClient


EXPERIMENT_NAME = "churn-continuous-training"


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def calculate_sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", required=True)

    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:5000"
    )

    args = parser.parse_args()

    run_dir = Path(args.run_dir)

    comparison_path = run_dir / "comparison.json"
    gate_path = run_dir / "quality_gate.json"
    model_path = run_dir / "model_candidate.joblib"

    report = load_json(comparison_path)
    gate = load_json(gate_path)

    ct_run_id = report["run_id"]

    if gate["run_id"] != ct_run_id:
        raise ValueError("Comparison / Quality Gate mismatch")

    if not re.fullmatch(r"[0-9TZ]+", ct_run_id):
        raise ValueError("Invalid CT run ID")

    # Verify artifact integrity without loading the model.

    actual_hash = calculate_sha256(model_path)

    integrity_ok = hmac.compare_digest(
        report["candidate_sha256"].lower(),
        actual_hash
    )

    integrity_ok = (
        integrity_ok
        and gate["checks"]["model_integrity"]["passed"]
    )

    mlflow.set_tracking_uri(args.tracking_uri)

    experiment = mlflow.set_experiment(EXPERIMENT_NAME)

    client = MlflowClient()

    # Avoid logging a completed run twice.

    existing_runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.ct_run_id = '{ct_run_id}'"
        )
    )

    for existing in existing_runs:

        if existing.data.tags.get("ct_logging_complete") == "true":

            if existing.info.status == "FINISHED":
                print("CT run already logged")
                print(f"MLflow run: {existing.info.run_id}")
                return

    with mlflow.start_run(
        run_name=f"ct-{report['model']}-{ct_run_id}"
    ) as run:

        mlflow.set_tags({
            "stage": "continuous-training",
            "ct_run_id": ct_run_id,
            "reference_type": report["reference_type"],
            "quality_gate": gate["quality_gate"],
            "policy_version": gate["policy_version"],
            "promotion_allowed": "false",
            "registry_status": "NOT_REGISTERED",
            "candidate_integrity_ok": str(integrity_ok).lower(),
            "train_sha256": report["train_sha256"],
            "reserve_sha256": report["reserve_sha256"],
            "candidate_sha256": report["candidate_sha256"]
        })

        mlflow.log_params({
            "model": report["model"],
            "seed": report["seed"],
            "threshold": report["threshold"],
            "reference_train_size": report["n_reference_train"],
            "new_training_data": report["n_ct_new_train"],
            "challenger_train_size": report["n_challenger_train"],
            "ct_validation_size": report["n_ct_validation"]
        })

        # Reference metrics
        mlflow.log_metrics({
            f"reference_{name}": value
            for name, value
            in report["reference_metrics"].items()
        })

        # Challenger metrics
        mlflow.log_metrics({
            f"challenger_{name}": value
            for name, value
            in report["challenger_metrics"].items()
        })

        # Performance differences
        mlflow.log_metrics({
            f"delta_{name}": value
            for name, value
            in report["delta_metrics"].items()
        })

        mlflow.log_metrics({
            "reference_train_seconds":
                report["reference_train_seconds"],

            "challenger_train_seconds":
                report["challenger_train_seconds"],

            "quality_gate_passed":
                int(gate["quality_gate"] == "PASSED"),

            "model_integrity_ok":
                int(integrity_ok)
        })

        # Store comparison and decision reports.

        mlflow.log_artifact(
            str(comparison_path),
            artifact_path="reports"
        )

        mlflow.log_artifact(
            str(gate_path),
            artifact_path="reports"
        )

        # Store the model only if the checksum is valid.
        # Do not deserialize or register the model.

        if integrity_ok:

            mlflow.log_artifact(
                str(model_path),
                artifact_path="candidate"
            )

            print("[PASS] Candidate artifact logged")

        else:
            print("[WARNING] Invalid model artifact not uploaded")

        mlflow.set_tag(
            "candidate_artifact_uploaded",
            str(integrity_ok).lower()
        )

        mlflow.set_tag("ct_logging_complete", "true")

        print("\n===== MLFLOW CT TRACKING =====")

        print(f"Experiment: {EXPERIMENT_NAME}")
        print(f"MLflow run ID: {run.info.run_id}")
        print(f"Quality Gate: {gate['quality_gate']}")
        print("Registry: NOT_REGISTERED")
        print("Automatic promotion: DISABLED")
        print("[PASS] CT experiment logged successfully")


if __name__ == "__main__":
    main()