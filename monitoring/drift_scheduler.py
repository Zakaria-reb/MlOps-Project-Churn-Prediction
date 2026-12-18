import os
import time
import subprocess
import tempfile
import sys

from pathlib import Path
from datetime import datetime, timezone

INTERVAL = int(os.getenv("DRIFT_INTERVAL_SECONDS", "300"))

REFERENCE = "/data/train.csv"
CURRENT = "/data/ct_reserve.csv"
OUTPUT = Path("/reports")


def log(message):
    timestamp = datetime.now(timezone.utc).isoformat()
    print(f"[{timestamp}] {message}", flush=True)


def run_drift_detection():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:

        subprocess.run(
            [
                sys.executable,
                "/app/code/drift_detection.py",
                "--reference", REFERENCE,
                "--current", CURRENT,
                "--output", tmp
            ],
            check=True,
            timeout=240
        )

        for filename in [
            "drift_report.html",
            "drift_report.json"
        ]:
            os.replace(
                Path(tmp) / filename,
                OUTPUT / filename
            )

    log("Drift report updated successfully")


def main():
    log(f"Drift scheduler started: interval={INTERVAL}s")

    while True:
        try:
            log("Starting drift detection")
            run_drift_detection()

        except Exception as error:
            log(f"Drift detection failed: {error}")

        log(f"Next execution in {INTERVAL} seconds")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()