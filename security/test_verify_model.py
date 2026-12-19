import hashlib
import json
import tempfile
import unittest

from pathlib import Path

from security.verify_model import (
    verify_model,
    ModelIntegrityError
)


class TestModelIntegrity(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        root = Path(self.tmp.name)

        self.model = root / "model.joblib"
        self.manifest = root / "model_manifest.json"

        self.model.write_bytes(b"original test artifact")

        self.metadata = {
            "manifest_version": "1.0.0",
            "model_name": "churn-model",
            "mlflow_model_version": "1",
            "sha256": hashlib.sha256(
                self.model.read_bytes()
            ).hexdigest()
        }

        self.manifest.write_text(
            json.dumps(self.metadata),
            encoding="utf-8"
        )

    def test_valid_model(self):
        result = verify_model(self.model, self.manifest)

        self.assertEqual(result["status"], "VERIFIED")

    def test_tampered_model(self):
        self.model.write_bytes(b"modified artifact")

        with self.assertRaises(ModelIntegrityError):
            verify_model(self.model, self.manifest)

    def test_missing_model(self):
        self.model.unlink()

        with self.assertRaises(ModelIntegrityError):
            verify_model(self.model, self.manifest)

    def test_missing_manifest(self):
        self.manifest.unlink()

        with self.assertRaises(ModelIntegrityError):
            verify_model(self.model, self.manifest)

    def test_invalid_hash(self):
        self.metadata["sha256"] = "invalid_hash"

        self.manifest.write_text(
            json.dumps(self.metadata),
            encoding="utf-8"
        )

        with self.assertRaises(ModelIntegrityError):
            verify_model(self.model, self.manifest)


if __name__ == "__main__":
    unittest.main()