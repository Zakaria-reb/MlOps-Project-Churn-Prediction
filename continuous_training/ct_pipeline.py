import argparse
import hashlib
import json
import math
import subprocess
import sys

from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]

RUNS = ROOT / "continuous_training/runs"

TRAIN = ROOT / "data/processed/train.csv"
RESERVE = ROOT / "data/processed/ct_reserve.csv"

PROMETHEUS = "http://127.0.0.1:9090"

def query_prometheus(expression):

    url = (
        f"{PROMETHEUS}/api/v1/query?"
        + urlencode({"query": expression})
    )

    with urlopen(url, timeout=10) as response:
        payload = json.load(response)

    if payload["status"] != "success":
        raise RuntimeError("Prometheus query failed")

    results = payload["data"]["result"]

    if len(results) != 1:
        raise RuntimeError(f"Missing or ambiguous metric: {expression}")

    value = float(results[0]["value"][1])

    if not math.isfinite(value):
        raise RuntimeError(f"Invalid metric: {expression}")

    return value

def sha256_file(path):

    with open(path, "rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

def already_processed(reserve_hash):

    for path in RUNS.glob("*/comparison.json"):

        report = json.loads(
            path.read_text(encoding="utf-8")
        )

        if report.get("reserve_sha256") == reserve_hash:
            return True

    return False

def check_auto_trigger():

    print("\n===== CT TRIGGER CHECK =====")

    security_up = query_prometheus(
        'up{job="churn-model-security"}'
    )

    drift_up = query_prometheus(
        'up{job="churn-data-drift"}'
    )

    if security_up != 1 or drift_up != 1:

        print("[SKIPPED] Monitoring exporters unavailable")
        return False

    integrity = query_prometheus(
        'churn_model_integrity_ok{job="churn-model-security"}'
    )

    drift = query_prometheus(
        'churn_drift_detected{job="churn-data-drift"}'
    )

    security_age = query_prometheus(
        "time() - churn_model_integrity_check_timestamp_seconds"
    )

    drift_age = query_prometheus(
        "time() - churn_drift_report_timestamp_seconds"
    )

    print(f"Model integrity: {int(integrity)}")
    print(f"Data drift detected: {int(drift)}")
    print(f"Security check age: {security_age:.1f}s")
    print(f"Drift report age: {drift_age:.1f}s")

    if not 0 <= security_age <= 30:

        print("[SKIPPED] Security check is stale")
        return False

    if not 0 <= drift_age <= 900:

        print("[SKIPPED] Drift report is stale")
        return False

    if integrity != 1:

        print("[SKIPPED] Official model integrity verification failed")
        return False

    if drift != 1:

        print("[SKIPPED] No data drift detected")
        return False

    report_path = ROOT / "monitoring/reports/drift_report.json"

    if not report_path.is_file():

        print("[SKIPPED] Drift report unavailable")
        return False

    latest_data_change = max(
        TRAIN.stat().st_mtime,
        RESERVE.stat().st_mtime
    )

    if report_path.stat().st_mtime < latest_data_change:

        print("[SKIPPED] Drift report older than input data")
        return False

    if already_processed(sha256_file(RESERVE)):

        print("[SKIPPED] CT batch already processed")
        return False

    print("[PASS] Automatic trigger conditions satisfied")

    return True

def execute(command):

    return subprocess.run(
        command,
        cwd=ROOT,
        check=False
    ).returncode

def run_pipeline():

    RUNS.mkdir(parents=True, exist_ok=True)

    previous_runs = set(RUNS.iterdir())

    train_hash = sha256_file(TRAIN)
    reserve_hash = sha256_file(RESERVE)

    print("\n===== STEP 1: CONTINUOUS TRAINING =====")

    code = execute([
        "docker", "run", "--rm",
        "--network", "none",
        "-v", f"{ROOT}:/project:ro",
        "-v", f"{RUNS}:/runs",
        "churn-ct:dev",
        "python", "-m",
        "continuous_training.train_candidate",
        "--output", "/runs"
    ])

    if code != 0:

        raise RuntimeError("Continuous training failed")

    new_runs = [
        path for path in RUNS.iterdir()
        if path.is_dir()
        and path not in previous_runs
        and (path / "comparison.json").is_file()
    ]

    if len(new_runs) != 1:

        raise RuntimeError("Could not identify new CT run")

    latest = new_runs[0]

    report = json.loads(
        (latest / "comparison.json").read_text(
            encoding="utf-8"
        )
    )

    if (
        report["train_sha256"] != train_hash
        or report["reserve_sha256"] != reserve_hash
        or sha256_file(TRAIN) != train_hash
        or sha256_file(RESERVE) != reserve_hash
    ):
        raise RuntimeError("Input data changed during training")

    print("\n===== STEP 2: QUALITY GATE =====")

    gate_code = execute([
        sys.executable,
        "-m",
        "continuous_training.quality_gate",
        "--run-dir", str(latest)
    ])

    if gate_code not in (0, 1):

        raise RuntimeError("Technical error in quality gate")

    print("\n===== STEP 3: MLFLOW TRACKING =====")

    code = execute([
        "docker", "compose",
        "-f", "docker-compose.ct-mlflow.yml",
        "exec", "-T",
        "mlflow-ct",
        "python", "/ct/log_ct_mlflow.py",
        "--run-dir", f"/ct/runs/{latest.name}"
    ])

    if code != 0:

        raise RuntimeError("MLflow logging failed")

    print("\n===== CT PIPELINE COMPLETED =====")

    if gate_code == 0:

        print("Quality Gate: PASSED")

    else:

        print("Quality Gate: REJECTED")

    print("Automatic promotion: DISABLED")
    print(f"Results: {latest}")

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["manual", "auto"],
        default="auto"
    )

    args = parser.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)

    lock = RUNS / ".ct.lock"

    try:
        lock.touch(exist_ok=False)

    except FileExistsError:

        print("[SKIPPED] Another CT execution may be running")
        return 0

    try:

        if args.mode == "auto":

            if not check_auto_trigger():
                return 0

        else:

            print("[MANUAL] Local CT experimentation")
            print("Official model will not be loaded or promoted")

        run_pipeline()

        return 0

    except Exception as error:

        print(f"[ERROR] CT pipeline failed: {error}")
        return 2

    finally:

        lock.unlink(missing_ok=True)

if __name__ == "__main__":
    sys.exit(main())