import argparse
import json
import os
import subprocess
import sys
import time

from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

RUNS = ROOT / "continuous_training/runs"

STATUS_FILE = RUNS / "scheduler_status.json"


def log(message):

    now = datetime.now(timezone.utc).isoformat()

    print(f"[{now}] {message}", flush=True)


def save_status(return_code):

    RUNS.mkdir(parents=True, exist_ok=True)

    status = {
        "last_check_timestamp_seconds": time.time(),
        "return_code": return_code,
        "status": "COMPLETED" if return_code == 0 else "ERROR"
    }

    temporary = STATUS_FILE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(status, indent=2),
        encoding="utf-8"
    )

    os.replace(temporary, STATUS_FILE)


def run_check():

    log("Starting automatic CT check")

    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "continuous_training.ct_pipeline",
            "--mode", "auto"
        ],
        cwd=ROOT,
        check=False
    )

    save_status(process.returncode)

    log(f"CT check finished: exit_code={process.returncode}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--interval",
        type=int,
        default=300
    )

    parser.add_argument(
        "--once",
        action="store_true"
    )

    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("Interval must be positive")

    log(f"CT scheduler started: interval={args.interval}s")

    try:

        while True:

            run_check()

            if args.once:
                break

            log(f"Next CT check in {args.interval} seconds")

            time.sleep(args.interval)

    except KeyboardInterrupt:

        log("CT scheduler stopped")


if __name__ == "__main__":
    main()