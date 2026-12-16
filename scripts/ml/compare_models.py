"""Compare les modèles de src/train.py : UN run MLflow par modèle (aucun enregistrement au Registry)."""
from __future__ import annotations

import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")

import mlflow
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from scripts.ml.common import dataset_version, git_info, load_params, resolve, tracking_uri
from scripts.ml.evaluate import compute_metrics
from scripts.ml.train import build_model
from src.features import build_pipeline
from src.preprocess import TARGET_COL


def main() -> int:
    warnings.filterwarnings("ignore")
    params = load_params()
    tr = params["training"]
    mlflow.set_tracking_uri(tracking_uri(params))
    mlflow.set_experiment(params["mlflow"]["experiment_comparison"])

    proc = resolve(params["data"]["processed_dir"])
    train, test = pd.read_csv(proc / "train.csv"), pd.read_csv(proc / "test.csv")
    Xtr, ytr = train.drop(columns=[TARGET_COL]), train[TARGET_COL]
    Xte, yte = test.drop(columns=[TARGET_COL]), test[TARGET_COL]

    git = git_info()
    version = dataset_version(resolve(params["data"]["raw_path"]))
    cv = StratifiedKFold(n_splits=tr["cv_folds"], shuffle=True, random_state=tr["seed"])

    for name, hp in tr["models"].items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({"stage": "comparison", "model": name, "git_sha": git["git_sha"],
                             "dataset_version": version})
            mlflow.log_params({"model": name, "seed": tr["seed"], "cv_folds": tr["cv_folds"],
                               **{f"hp.{k}": v for k, v in hp.items()}})

            pipe = build_pipeline(build_model(name, hp, tr["seed"]))
            scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
            t0 = time.time()
            pipe.fit(Xtr, ytr)
            fit_s = time.time() - t0
            m = compute_metrics(yte, pipe.predict_proba(Xte)[:, 1], params["evaluation"]["threshold"])

            mlflow.log_metrics({"cv_roc_auc_mean": float(scores.mean()), "cv_roc_auc_std": float(scores.std()),
                                "fit_seconds": fit_s,
                                **{f"test_{k}": v for k, v in m.items() if k in ("f1", "recall", "precision", "roc_auc", "avg_precision")}})
            print(f"{name:<20} CV ROC-AUC {scores.mean():.4f} ± {scores.std():.4f} | test F1 {m['f1']:.4f} | {fit_s:.1f}s")
    print("Sélection du modèle : sur la CV (train), jamais sur le test final.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
