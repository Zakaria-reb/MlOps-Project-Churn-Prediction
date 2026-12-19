"""Unit tests with temporary byte fixtures; no real model or registry used."""
import json
import tempfile
import unittest
from pathlib import Path

from continuous_training.promotion_guard import (
    evaluate_promotion, plan_rollback, sha256_file,
)


class PromotionGuardTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = self.root / "test-run"
        self.run.mkdir()
        self.official = self.root / "official.joblib"
        self.official.write_bytes(b"official unit-test fixture only")
        self.candidate = self.run / "model_candidate.joblib"
        self.candidate.write_bytes(b"candidate unit-test fixture only")
        self.manifest_path = self.root / "manifest.json"
        self.manifest = {
            "model_name": "churn-model", "mlflow_model_version": "1",
            "mlflow_run_id": "unit-test-official", "sha256": sha256_file(self.official),
        }
        self.write(self.manifest_path, self.manifest)
        self.comparison = {
            "run_id": self.run.name, "reference_type": "official_champion",
            "reference_model_version": "1", "reference_sha256": self.manifest["sha256"],
            "candidate_sha256": sha256_file(self.candidate),
            "final_test_used_for_evaluation": False,
            "reference_metrics": {k: 0.5 for k in ("f1", "recall", "roc_auc")},
            "challenger_metrics": {k: 0.6 for k in ("f1", "recall", "roc_auc")},
            "delta_metrics": {k: 0.1 for k in ("f1", "recall", "roc_auc")},
        }
        self.gate = {
            "run_id": self.run.name, "policy_version": "ct-quality-v1",
            "reference_type": "official_champion", "quality_gate": "ACCEPTED",
            "promotion_allowed": True,
            "checks": {k: {"reference": 0.5, "challenger": 0.6,
                           "delta": 0.1, "passed": True}
                       for k in ("f1", "recall", "roc_auc")},
        }
        digest = self.comparison["candidate_sha256"]
        self.gate["checks"]["model_integrity"] = {
            "expected_sha256": digest, "actual_sha256": digest, "passed": True
        }
        self.save_reports()
        self.record_path = self.root / "release-record.json"
        self.record = {
            "model_name": "churn-model", "current_version": "2",
            "previous_release": {
                "model_version": "1", "mlflow_run_id": self.manifest["mlflow_run_id"],
                "sha256": self.manifest["sha256"],
                "image_ref": "example.invalid/unit-test@sha256:" + "a" * 64,
                "ci_cd": "PASSED", "staging": "PASSED",
                "deployment_healthy": True, "approval_id": "test-only",
            },
        }
        self.write(self.record_path, self.record)

    @staticmethod
    def write(path, data):
        path.write_text(json.dumps(data), encoding="utf-8")

    def save_reports(self):
        self.write(self.run / "comparison.json", self.comparison)
        self.write(self.run / "quality_gate.json", self.gate)

    def check(self):
        return evaluate_promotion(self.run, self.official, self.manifest_path)

    def rollback(self, current="2", incident="unit-test incident"):
        return plan_rollback(self.record_path, self.official, self.manifest_path, current, incident)

    def assert_blocked(self, report, check):
        self.assertEqual(report["decision"], "BLOCKED")
        self.assertIn(check, report["failed_checks"])
        self.assertFalse(report["promotion_authorized"])
        self.assertFalse(report["registry_modified"])

    def test_positive_preflight_only_requires_review(self):
        report = self.check()
        self.assertEqual(report["decision"], "REVIEW_REQUIRED")
        self.assertFalse(report["promotion_authorized"])
        self.assertFalse(report["deployment_modified"])

    def test_rejected_gate(self):
        self.gate.update(quality_gate="REJECTED", promotion_allowed=False)
        self.save_reports()
        self.assert_blocked(self.check(), "quality_gate_accepted")

    def test_forged_pass_with_lower_f1(self):
        self.comparison["challenger_metrics"]["f1"] = 0.4
        self.save_reports()
        self.assert_blocked(self.check(), "f1_non_regression")

    def test_local_reference_rejected(self):
        self.gate["reference_type"] = self.comparison["reference_type"] = "local_retrained_reference"
        self.save_reports()
        self.assert_blocked(self.check(), "official_champion_reference")

    def test_official_hash_mismatch(self):
        self.official.write_bytes(b"changed")
        self.assert_blocked(self.check(), "official_model_integrity")

    def test_candidate_hash_mismatch(self):
        self.candidate.write_bytes(b"changed")
        self.assert_blocked(self.check(), "candidate_integrity")

    def test_run_id_mismatch(self):
        self.gate["run_id"] = "another-run"
        self.save_reports()
        self.assert_blocked(self.check(), "same_ct_run")

    def test_invalid_policy(self):
        self.gate["policy_version"] = "unknown"
        self.save_reports()
        self.assert_blocked(self.check(), "known_quality_policy")

    def test_final_test_used_rejected(self):
        self.comparison["final_test_used_for_evaluation"] = True
        self.save_reports()
        self.assert_blocked(self.check(), "final_test_not_used_for_selection")

    def test_rollback_plan_review_only(self):
        report = self.rollback()
        self.assertEqual(report["decision"], "REVIEW_REQUIRED")
        self.assertEqual(report["target_version"], "1")
        self.assertFalse(report["registry_modified"])
        self.assertFalse(report["deployment_modified"])

    def test_rollback_tampered_target(self):
        self.official.write_bytes(b"changed")
        self.assert_blocked(self.rollback(), "previous_artifact_integrity")

    def test_rollback_wrong_current_version(self):
        self.assert_blocked(self.rollback(current="3"), "current_version_matches_record")

    def test_rollback_unvalidated_previous_release(self):
        self.record["previous_release"]["staging"] = "FAILED"
        self.write(self.record_path, self.record)
        self.assert_blocked(self.rollback(), "previous_staging_recorded_pass")

    def test_rollback_floating_image_tag(self):
        self.record["previous_release"]["image_ref"] = "example.invalid/unit-test:latest"
        self.write(self.record_path, self.record)
        self.assert_blocked(self.rollback(), "pinned_previous_image")

    def test_rollback_missing_incident(self):
        self.assert_blocked(self.rollback(incident=""), "incident_documented")


if __name__ == "__main__":
    unittest.main()
