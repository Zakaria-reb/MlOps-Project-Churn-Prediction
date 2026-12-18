import argparse
import hashlib
import hmac
import json
import re
import sys

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class ModelIntegrityError(Exception):
    pass


def calculate_sha256(model_path):
    with open(model_path, "rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def verify_model(model_path, manifest_path):

    model_path = Path(model_path)
    manifest_path = Path(manifest_path)

    if not model_path.is_file():
        raise ModelIntegrityError("Model file not found")

    if not manifest_path.is_file():
        raise ModelIntegrityError("Manifest file not found")

    with open(manifest_path, encoding="utf-8-sig") as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict):
        raise ModelIntegrityError("Invalid manifest structure")

    if manifest.get("manifest_version") != "1.0.0":
        raise ModelIntegrityError("Unsupported manifest version")

    expected_hash = manifest.get("sha256")

    if not isinstance(expected_hash, str) or not re.fullmatch(
        r"[a-fA-F0-9]{64}", expected_hash
    ):
        raise ModelIntegrityError("Invalid manifest SHA-256")

    expected_hash = expected_hash.lower()
    actual_hash = calculate_sha256(model_path)

    if not hmac.compare_digest(expected_hash, actual_hash):
        raise ModelIntegrityError(
            f"SHA-256 mismatch\n"
            f"Expected: {expected_hash}\n"
            f"Actual:   {actual_hash}"
        )

    return {
        "status": "VERIFIED",
        "model_name": manifest.get("model_name"),
        "model_version": manifest.get("mlflow_model_version"),
        "sha256": actual_hash
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default=str(ROOT / "models/model.joblib")
    )

    parser.add_argument(
        "--manifest",
        default=str(ROOT / "contracts/model_manifest.json")
    )

    args = parser.parse_args()

    try:
        result = verify_model(args.model, args.manifest)

        print("[PASS] Model integrity verified")
        print(json.dumps(result, indent=2))

        return 0

    except (ModelIntegrityError, OSError, ValueError) as error:
        print("[FAIL] Model integrity verification failed")
        print(error)
        return 1


if __name__ == "__main__":
    sys.exit(main())