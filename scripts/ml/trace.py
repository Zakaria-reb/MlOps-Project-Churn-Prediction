"""Preuve de traçabilité : alias MLflow -> run -> commit Git -> hash DVC -> modèle livré."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys

import mlflow
import yaml
from mlflow import MlflowClient

from scripts.ml.common import ROOT, load_params, resolve, sha256_file, tracking_uri


def git_show(sha: str, path: str) -> bytes:
    return subprocess.run(["git", "show", f"{sha}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alias", default="candidate")
    args = ap.parse_args(argv)

    params = load_params()
    mlflow.set_tracking_uri(tracking_uri(params))
    client, name = MlflowClient(), params["mlflow"]["registered_model"]

    mv = client.get_model_version_by_alias(name, args.alias)
    t = mv.tags
    print(f"MLflow : {name} v{mv.version} (alias '{args.alias}'), run {mv.run_id}")
    checks: list[tuple[str, bool]] = []

    sha = t["git_sha"]
    try:
        git_show(sha, "dvc.yaml")
        checks.append((f"commit Git {sha[:7]} existe", True))
        lock = git_show(sha, "dvc.lock")
        checks.append(("dvc.lock du commit == dvc.lock enregistré dans MLflow", hashlib.sha256(lock).hexdigest() == t["dvc_lock_sha256"]))
        dvc_file = yaml.safe_load(git_show(sha, "data/WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc"))
        checks.append(("hash DVC du dataset au commit == version enregistrée", "dvc-md5:" + dvc_file["outs"][0]["md5"] == t["dataset_version"]))
    except subprocess.CalledProcessError:
        checks.append((f"commit Git {sha[:7]} introuvable", False))

    model = resolve("models/model.joblib")
    if model.exists():
        checks.append(("SHA-256 de models/model.joblib == SHA du candidat", sha256_file(model) == t["model_sha256"]))
    manifest = resolve("contracts/model_manifest.json")
    if manifest.exists():
        mf = json.loads(manifest.read_text(encoding="utf-8"))
        checks.append(("manifeste : version MLflow cohérente", mf["mlflow_model_version"] == str(mv.version)))
        checks.append(("manifeste : SHA-256 cohérent", mf["sha256"] == t["model_sha256"]))

    print(f"Git    : {sha}\nDVC    : {t['dataset_version']}\nSHA256 : {t['model_sha256']}\n")
    for label, ok in checks:
        print(f"[{'OK' if ok else 'ÉCHEC'}] {label}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
