"""Read-only promotion preflight and rollback planner.

No MLflow alias, model artifact or deployment is modified. JSON evidence is
local evidence, not authenticated CI/CD or registry proof. A positive result
means manual review is possible, never authorization to deploy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

POLICY = "ct-quality-v1"
MODEL_NAME = "churn-model"
METRICS = ("f1", "recall", "roc_auc")
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")
IMAGE_PATTERN = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_sha(value: object) -> bool:
    return isinstance(value, str) and SHA_PATTERN.fullmatch(value) is not None


def version(value: object) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return ""
    number = str(value)
    return number if re.fullmatch(r"[1-9][0-9]*", number) else ""


def metric(value: object) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def close(a: object, b: object) -> bool:
    return type(a) in (int, float) and type(b) in (int, float) and math.isclose(
        a, b, rel_tol=1e-9, abs_tol=1e-12
    )


def obj(data: dict, key: str) -> dict:
    value = data.get(key)
    return value if isinstance(value, dict) else {}


def result(action: str, checks: dict, **details) -> dict:
    failed = [name for name, passed in checks.items() if not passed]
    return {
        "action": action,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "BLOCKED" if failed else "REVIEW_REQUIRED",
        "checks": checks,
        "failed_checks": failed,
        "promotion_authorized": False,
        "registry_modified": False,
        "deployment_modified": False,
        **details,
    }


def evaluate_promotion(run_dir: Path, model_path: Path, manifest_path: Path) -> dict:
    """Read actual CT reports and hash both artifacts, without loading pickle."""
    checks: dict[str, bool] = {}
    errors: dict[str, str] = {}

    def load(name: str, path: Path) -> dict:
        try:
            value = read_json(path)
            checks[name] = True
            return value
        except (OSError, ValueError) as exc:
            checks[name] = False
            errors[name] = str(exc)
            return {}

    def hash_artifact(name: str, path: Path) -> str:
        try:
            value = sha256_file(path)
            checks[name] = True
            return value
        except OSError as exc:
            checks[name] = False
            errors[name] = str(exc)
            return ""

    gate = load("quality_report_readable", run_dir / "quality_gate.json")
    comparison = load("comparison_report_readable", run_dir / "comparison.json")
    manifest = load("official_manifest_readable", manifest_path)
    candidate_hash = hash_artifact("candidate_readable", run_dir / "model_candidate.joblib")
    official_hash = hash_artifact("official_model_readable", model_path)

    checks["same_ct_run"] = bool(
        gate.get("run_id") == comparison.get("run_id") == run_dir.name
    )
    checks["known_quality_policy"] = gate.get("policy_version") == POLICY
    checks["quality_gate_accepted"] = gate.get("quality_gate") == "ACCEPTED"
    checks["promotion_allowed_by_gate"] = gate.get("promotion_allowed") is True
    checks["official_champion_reference"] = (
        comparison.get("reference_type") == gate.get("reference_type") == "official_champion"
    )
    checks["official_manifest_identity"] = bool(
        manifest.get("model_name") == MODEL_NAME
        and version(manifest.get("mlflow_model_version"))
        and manifest.get("mlflow_run_id")
    )
    checks["official_model_integrity"] = (
        valid_sha(manifest.get("sha256")) and official_hash == manifest.get("sha256")
    )
    # New fields required in any future official champion comparison.
    checks["reference_bound_to_official_artifact"] = bool(
        version(comparison.get("reference_model_version"))
        and version(comparison.get("reference_model_version")) == version(manifest.get("mlflow_model_version"))
        and valid_sha(comparison.get("reference_sha256"))
        and comparison.get("reference_sha256") == official_hash
    )
    checks["final_test_not_used_for_selection"] = (
        comparison.get("final_test_used_for_evaluation") is False
    )

    gate_checks = obj(gate, "checks")
    integrity = obj(gate_checks, "model_integrity")
    expected = comparison.get("candidate_sha256")
    checks["candidate_integrity"] = bool(
        valid_sha(expected)
        and candidate_hash == expected
        and integrity.get("passed") is True
        and integrity.get("expected_sha256") == expected
        and integrity.get("actual_sha256") == expected
    )
    reference = obj(comparison, "reference_metrics")
    challenger = obj(comparison, "challenger_metrics")
    deltas = obj(comparison, "delta_metrics")
    for name in METRICS:
        old, new = reference.get(name), challenger.get(name)
        check = obj(gate_checks, name)
        checks[f"{name}_non_regression"] = bool(
            metric(old)
            and metric(new)
            and new >= old
            and check.get("passed") is True
            and close(check.get("reference"), old)
            and close(check.get("challenger"), new)
            and close(check.get("delta"), new - old)
            and close(deltas.get(name), new - old)
        )
    return result(
        "promotion_preflight", checks, run_id=run_dir.name,
        expected_official_sha256=manifest.get("sha256"),
        actual_official_sha256=official_hash,
        candidate_sha256=candidate_hash,
        file_errors=errors,
        pending_external_validation=[
            "Verify official registry champion identity and candidate version/run/artifact.",
            "Verify CI/CD and staging evidence for exact candidate and image digest.",
            "Obtain human release approval; use existing controlled alias/deployment procedure.",
        ],
        registry_verification="NOT_PERFORMED",
    )


def plan_rollback(record_path: Path, target_model: Path, target_manifest: Path,
                  current_version: str, incident: str) -> dict:
    """Prepare a dry-run rollback from a previous approved deployment record.

    Record and observed current version must be independently verified by the
    release operator. This function does not trust them as authorization.
    """
    checks: dict[str, bool] = {}
    errors: dict[str, str] = {}
    record, manifest, digest = {}, {}, ""
    for name, path in (("record", record_path), ("target_manifest", target_manifest)):
        try:
            data = read_json(path)
            checks[f"{name}_readable"] = True
            if name == "record":
                record = data
            else:
                manifest = data
        except (OSError, ValueError) as exc:
            checks[f"{name}_readable"] = False
            errors[name] = str(exc)
    try:
        digest = sha256_file(target_model)
        checks["target_model_readable"] = True
    except OSError as exc:
        checks["target_model_readable"] = False
        errors["target_model"] = str(exc)

    previous = obj(record, "previous_release")
    target_version = version(previous.get("model_version"))
    observed = version(current_version)
    checks["incident_documented"] = bool(incident.strip())
    checks["known_model"] = (
        record.get("model_name") == manifest.get("model_name") == MODEL_NAME
    )
    checks["current_version_matches_record"] = bool(
        observed and version(record.get("current_version")) == observed
    )
    checks["previous_version_is_distinct"] = bool(target_version and target_version != observed)
    checks["previous_release_identity"] = bool(
        target_version
        and target_version == version(manifest.get("mlflow_model_version"))
        and isinstance(previous.get("mlflow_run_id"), str)
        and previous.get("mlflow_run_id")
        and previous.get("mlflow_run_id") == manifest.get("mlflow_run_id")
    )
    checks["previous_artifact_integrity"] = bool(
        valid_sha(previous.get("sha256"))
        and previous.get("sha256") == manifest.get("sha256") == digest
    )
    checks["pinned_previous_image"] = bool(
        isinstance(previous.get("image_ref"), str)
        and IMAGE_PATTERN.fullmatch(previous["image_ref"])
    )
    checks["previous_ci_cd_recorded_pass"] = previous.get("ci_cd") == "PASSED"
    checks["previous_staging_recorded_pass"] = previous.get("staging") == "PASSED"
    checks["previous_deployment_recorded_healthy"] = previous.get("deployment_healthy") is True
    checks["previous_release_approval_recorded"] = bool(
        isinstance(previous.get("approval_id"), str) and previous["approval_id"].strip()
    )
    return result(
        "rollback_plan", checks, current_version=observed, target_version=target_version,
        target_image=previous.get("image_ref"), target_sha256=digest, incident=incident,
        file_errors=errors, registry_verification="NOT_PERFORMED",
        pending_external_validation=[
            "Confirm actual deployed version and official registry champion.",
            "Authenticate prior approval and CI/CD/staging evidence; verify target registry artifact.",
            "Redeploy the previously approved image digest and verify readiness and version.",
            "Coordinate registry alias update with the deployment and keep an audit record.",
        ],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    p = subs.add_parser("check", help="Read-only CT candidate preflight")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--model", type=Path, default=Path("models/model.joblib"))
    p.add_argument("--manifest", type=Path, default=Path("contracts/model_manifest.json"))
    r = subs.add_parser("rollback", help="Read-only rollback plan")
    r.add_argument("--release-record", type=Path, required=True)
    r.add_argument("--target-model", type=Path, required=True)
    r.add_argument("--target-manifest", type=Path, required=True)
    r.add_argument("--current-version", required=True)
    r.add_argument("--incident", required=True)
    args = parser.parse_args(argv)
    if args.action == "check":
        report = evaluate_promotion(args.run_dir, args.model, args.manifest)
        output = args.run_dir / "promotion_preflight.json"
        # A report is an audit artifact, not authorization.
        try:
            output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"[ERROR] Cannot write preflight report: {exc}")
            return 2
        print(f"Report: {output}")
    else:
        report = plan_rollback(args.release_record, args.target_model, args.target_manifest,
                               args.current_version, args.incident)
    print(json.dumps(report, indent=2))
    print("No registry or deployment changes were performed.")
    if report["file_errors"]:
        return 2
    return 1 if report["decision"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
