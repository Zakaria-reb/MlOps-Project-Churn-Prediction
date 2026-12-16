"""Journalise le modèle produit par DVC dans MLflow, l'enregistre (alias `candidate`)
et écrit contracts/model_manifest.json. Ne promeut JAMAIS en `champion`."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import warnings
from importlib.metadata import version as pkg_version

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient

from scripts.ml.common import (
    CODE_PATHS, dvc_is_up_to_date, git_info, git_is_clean, load_params,
    resolve, sha256_file, tracking_uri,
)

MANIFEST = "contracts/model_manifest.json"
RESULT_PATHS = CODE_PATHS + ["dvc.lock", "metrics/metrics.json"]
# MLflow >= 3 sérialise les modèles sklearn avec skops et refuse les types non déclarés.
# Liste blanche explicite : uniquement les types XGBoost que NOTRE pipeline utilise.
TRUSTED_TYPES = ["xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"]


def main(argv: list[str] | None = None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-dirty", action="store_true", help="(déconseillé) ignorer les modifications non commitées")
    args = ap.parse_args(argv)

    params = load_params()
    cfg = params["mlflow"]

    # --- garde-fous de traçabilité -------------------------------------------------
    if not args.allow_dirty:
        if not git_is_clean(RESULT_PATHS):
            print("ERREUR: code, dvc.lock ou metrics.json non commités. Commitez d'abord les résultats de `dvc repro`.", file=sys.stderr)
            return 1
        ok, out = dvc_is_up_to_date()
        if not ok:
            print(f"ERREUR: le workspace ne correspond pas à dvc.lock :\n{out}\nLancez `dvc repro`.", file=sys.stderr)
            return 1

    model_path = resolve("models/model.joblib")
    metrics = json.loads(resolve("metrics/metrics.json").read_text(encoding="utf-8"))
    info = json.loads(resolve("models/train_info.json").read_text(encoding="utf-8"))
    git = git_info()
    sha_model = sha256_file(model_path)
    sha_lock = sha256_file(resolve("dvc.lock"))
    tags = {"git_sha": git["git_sha"], "git_branch": git["git_branch"],
            "dataset_version": metrics["dataset_version"], "dvc_lock_sha256": sha_lock,
            "model_sha256": sha_model, "stage": "candidate"}

    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(cfg["experiment_candidates"])
    client = MlflowClient()

    # --- idempotence : éviter de réenregistrer un modèle identique ---
    registered_name = cfg["registered_model"]

    try:
        versions = client.search_model_versions(f"name='{registered_name}'")
    except Exception as exc:
        print(f"ERREUR lors de la recherche des versions MLflow : {exc}", file=sys.stderr)
        return 1

    for existing in versions:
        existing_tags = existing.tags

        same_model = (
            existing_tags.get("model_sha256") == sha_model
            and existing_tags.get("dvc_lock_sha256") == sha_lock
            and existing_tags.get("dataset_version") == str(tags["dataset_version"])
        )

        if same_model:
            client.set_registered_model_alias(
                registered_name, "candidate", existing.version
            )
            print(
                f"Modèle IDENTIQUE déjà enregistré : "
                f"{registered_name} v{existing.version}."
            )
            print("Aucune nouvelle version créée.")

            manifest_path = resolve(MANIFEST)
            if manifest_path.exists():
                manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
                manifest["mlflow_model_version"] = str(existing.version)
                manifest["mlflow_run_id"] = existing.run_id
                manifest["mlflow_alias"] = "candidate"
                manifest_path.write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

            return 0

    sample = pd.read_json(resolve("contracts/sample_request.json"), typ="series").to_frame().T
    sample = sample.astype({"tenure": "int64", "MonthlyCharges": "float64", "TotalCharges": "float64"})
    pipeline = joblib.load(model_path)  # artefact produit par NOTRE pipeline (source de confiance)

    with mlflow.start_run(run_name=f"candidate-{info['model']}-{git['git_sha'][:7]}") as run:
        mlflow.set_tags(tags)
        mlflow.log_params({
            "model": info["model"], "seed": info["seed"],
            **{f"hp.{k}": v for k, v in info["hyperparameters"].items()},
            "split.seed": params["split"]["seed"], "split.test_size": params["split"]["test_size"],
            "split.ct_reserve_size": params["split"]["ct_reserve_size"],
            "evaluation.threshold": params["evaluation"]["threshold"],
        })
        mlflow.log_metrics({k: metrics[k] for k in ("f1", "recall", "precision", "roc_auc", "avg_precision")})
        mlflow.log_metrics({"train_seconds": info["train_seconds"], "n_train": info["n_train"], "n_test": metrics["n_test"]})
        for f in ("metrics/metrics.json", "params.yaml", "dvc.lock", "contracts/schema.json", "models/train_info.json"):
            mlflow.log_artifact(str(resolve(f)), artifact_path="provenance")
        mlflow.log_artifacts(str(resolve("metrics/plots")), artifact_path="plots")
        mlflow.log_artifact(str(model_path), artifact_path="contract")  # le fichier exact du contrat
        mlflow.sklearn.log_model(pipeline, name="model", input_example=sample, skops_trusted_types=TRUSTED_TYPES)
        run_id = run.info.run_id

    mv = mlflow.register_model(f"runs:/{run_id}/model", cfg["registered_model"])
    for k, v in tags.items():
        client.set_model_version_tag(cfg["registered_model"], mv.version, k, v)
    client.set_registered_model_alias(cfg["registered_model"], "candidate", mv.version)

    manifest = {
        "manifest_version": "1.0.0",
        "model_name": cfg["registered_model"],
        "mlflow_model_version": str(mv.version),
        "mlflow_run_id": run_id,
        "mlflow_alias": "candidate",
        "model_path": "models/model.joblib",
        "sha256": sha_model,
        "serialization_format": "joblib (pickle) : ne désérialiser qu'un artefact de provenance vérifiée",
        "git_sha": git["git_sha"],
        "dvc": {"dataset_version": metrics["dataset_version"], "dvc_lock_sha256": sha_lock},
        "metrics": {k: metrics[k] for k in ("f1", "recall", "roc_auc")},
        "protocol": metrics["protocol"],
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(),
                        **{p: pkg_version(p) for p in ("scikit-learn", "xgboost", "pandas", "numpy", "joblib", "mlflow")}},
    }
    resolve(MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Candidat enregistré : {cfg['registered_model']} v{mv.version} (alias 'candidate'), run {run_id[:8]}")
    print(f"Manifeste écrit : {MANIFEST}  (sha256 modèle {sha_model[:12]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
