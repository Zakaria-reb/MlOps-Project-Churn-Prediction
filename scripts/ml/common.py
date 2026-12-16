"""Utilitaires partagés par les scripts CLI de scripts/ml/."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CODE_PATHS = ["src", "scripts", "params.yaml", "dvc.yaml", "contracts"]


def load_params(path: Path | str = ROOT / "params.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str | Path) -> Path:
    """Chemin relatif au dépôt -> chemin absolu (indépendant du dossier courant)."""
    return ROOT / rel


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def git_info() -> dict:
    """SHA du commit courant (HEAD) et indicateur de code modifié non commité."""
    try:
        return {
            "git_sha": _git("rev-parse", "HEAD"),
            "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            # on ne regarde que le code : metrics.json/dvc.lock changent à chaque repro
            "git_dirty_code": bool(_git("status", "--porcelain", "--", *CODE_PATHS)),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_sha": "unknown", "git_branch": "unknown", "git_dirty_code": None}


def dataset_version(raw_path: Path) -> str:
    """Version du dataset : hash MD5 DVC si le fichier .dvc existe, sinon SHA-256."""
    dvc_file = Path(str(raw_path) + ".dvc")
    if dvc_file.exists():
        info = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
        return "dvc-md5:" + info["outs"][0]["md5"]
    return "sha256:" + sha256_file(raw_path)


def flatten(d: dict, prefix: str = "") -> dict:
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    out: dict = {}
    for key, value in d.items():
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}."))
        else:
            out[f"{prefix}{key}"] = value
    return out


def git_is_clean(paths: list[str]) -> bool:
    """Vrai si aucun de ces chemins n'a de modification non commitée."""
    try:
        return not _git("status", "--porcelain", "--", *paths)
    except (OSError, subprocess.CalledProcessError):
        return False


def dvc_is_up_to_date() -> tuple[bool, str]:
    """Le workspace correspond-il à dvc.yaml/dvc.lock ? (`dvc status`)"""
    import sys

    r = subprocess.run(
        [sys.executable, "-m", "dvc", "status"], cwd=ROOT, capture_output=True, text=True
    )
    out = (r.stdout + r.stderr).strip()
    return ("up to date" in out and r.returncode == 0), out


def tracking_uri(params: dict) -> str:
    """MLFLOW_TRACKING_URI (variable d'environnement) prioritaire sur params.yaml."""
    import os

    return os.environ.get("MLFLOW_TRACKING_URI") or params["mlflow"]["tracking_uri"]
