"""Chargement sécurisé du modèle avec vérification d'intégrité SHA-256."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = ROOT / "models" / "model.joblib"
DEFAULT_MANIFEST_PATH = ROOT / "contracts" / "model_manifest.json"


@dataclass
class ModelState:
    """État du modèle chargé au démarrage de l'application."""

    pipeline: Any | None = None
    ready: bool = False
    error: str | None = None
    model_name: str = "unknown"
    model_version: str = "unknown"
    model_sha256: str = ""


def compute_sha256(file_path: Path) -> str:
    """Calcule l'empreinte SHA-256 hexadécimale d'un fichier."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_verified_model(
    model_path: Path | None = None,
    manifest_path: Path | None = None,
) -> ModelState:
    """Vérifie le SHA-256 du modèle contre le manifeste avant désérialisation joblib."""
    resolved_model = model_path or Path(os.environ.get("CHURN_MODEL_PATH", DEFAULT_MODEL_PATH))
    resolved_manifest = manifest_path or Path(
        os.environ.get("CHURN_MANIFEST_PATH", DEFAULT_MANIFEST_PATH)
    )

    if not resolved_manifest.is_file():
        return ModelState(error=f"Manifest not found: {resolved_manifest.name}")

    try:
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return ModelState(error=f"Invalid manifest: {exc}")

    expected_sha = str(manifest.get("sha256", "")).strip().lower()
    if not expected_sha:
        return ModelState(error="Manifest missing sha256 field.")

    if not resolved_model.is_file():
        return ModelState(error=f"Model artifact not found: {resolved_model.name}")

    actual_sha = compute_sha256(resolved_model).lower()
    if not hmac.compare_digest(actual_sha, expected_sha):
        return ModelState(
            error=(
                "SHA-256 mismatch between model artifact and manifest: "
                "refusing to deserialize untrusted pickle."
            )
        )

    try:
        pipeline = joblib.load(resolved_model)
    except Exception as exc:  # pragma: no cover - defensive guard
        return ModelState(error=f"Failed to load model artifact: {exc}")

    return ModelState(
        pipeline=pipeline,
        ready=True,
        error=None,
        model_name=str(manifest.get("model_name", "churn-model")),
        model_version=str(manifest.get("mlflow_model_version", "unknown")),
        model_sha256=actual_sha,
    )
