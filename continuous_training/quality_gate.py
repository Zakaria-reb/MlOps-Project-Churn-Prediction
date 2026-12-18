import argparse
import hashlib
import hmac
import json
import math
import sys

from pathlib import Path


QUALITY_METRICS = ["f1", "recall", "roc_auc"]


def calculate_sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def evaluate_quality_gate(run_dir):

    run_dir = Path(run_dir)

    report_path = run_dir / "comparison.json"
    model_path = run_dir / "model_candidate.joblib"

    with open(report_path, encoding="utf-8") as file:
        report = json.load(file)

    reference = report["reference_metrics"]
    challenger = report["challenger_metrics"]

    checks = {}

    for metric in QUALITY_METRICS:

        ref = float(reference[metric])
        candidate = float(challenger[metric])

        if not (
            math.isfinite(ref)
            and math.isfinite(candidate)
            and 0 <= ref <= 1
            and 0 <= candidate <= 1
        ):
            raise ValueError(f"Invalid metric: {metric}")

        checks[metric] = {
            "reference": ref,
            "challenger": candidate,
            "delta": candidate - ref,
            "passed": candidate >= ref
        }

    expected_hash = report["candidate_sha256"]
    actual_hash = calculate_sha256(model_path)

    checks["model_integrity"] = {
        "expected_sha256": expected_hash,
        "actual_sha256": actual_hash,
        "passed": hmac.compare_digest(
            expected_hash.lower(),
            actual_hash
        )
    }

    passed = all(
        check["passed"] for check in checks.values()
    )

    decision = {
        "run_id": report["run_id"],
        "policy_version": "ct-quality-v1",
        "reference_type": report["reference_type"],
        "quality_gate": "PASSED" if passed else "REJECTED",
        "checks": checks,
        "promotion_allowed": False,
        "promotion_status": "NOT_AUTHORIZED"
    }

    output = run_dir / "quality_gate.json"

    output.write_text(
        json.dumps(decision, indent=2),
        encoding="utf-8"
    )

    print("\n===== QUALITY GATE =====")

    for name, check in checks.items():

        status = "PASS" if check["passed"] else "FAIL"

        print(f"{name:20s}: {status}")

    print(f"\nFinal decision: {decision['quality_gate']}")
    print("Automatic promotion: DISABLED")
    print(f"Report: {output}")

    return passed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--run-dir", required=True)

    args = parser.parse_args()

    try:
        passed = evaluate_quality_gate(args.run_dir)
        return 0 if passed else 1

    except (OSError, ValueError, KeyError, TypeError) as error:

        print(f"[ERROR] Quality gate failed: {error}")

        return 2


if __name__ == "__main__":
    sys.exit(main())