"""Stage DVC `train` : entraîne le modèle choisi dans params.yaml -> models/model.joblib."""
from __future__ import annotations

import json
import sys
import time
import warnings

import joblib
import pandas as pd
from sklearn.base import clone

from scripts.ml.common import load_params, resolve
from src.features import build_pipeline
from src.preprocess import TARGET_COL
from src.train import MODELS

MODEL_OUT = "models/model.joblib"
INFO_OUT = "models/train_info.json"


def build_model(name: str, hyperparams: dict, seed: int):
    """Reprend le modèle défini dans src/train.py et applique les hyperparamètres de params.yaml."""
    if name not in MODELS:
        raise SystemExit(f"Modèle inconnu: {name!r}. Choix: {sorted(MODELS)}")
    return clone(MODELS[name]).set_params(**hyperparams, random_state=seed)


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)  # bruit XGBoost use_label_encoder
    params = load_params()
    tr = params["training"]
    name = tr["model"]

    train = pd.read_csv(resolve(params["data"]["processed_dir"]) / "train.csv")
    X = train.drop(columns=[TARGET_COL, "customerID"])
    y = train[TARGET_COL]
    pipeline = build_pipeline(build_model(name, tr["models"][name], tr["seed"]))
    t0 = time.time()
    pipeline.fit(X, y)
    seconds = time.time() - t0
    print(f"Modèle {name} entraîné sur {len(X)} lignes en {seconds:.1f}s")

    out = resolve(MODEL_OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out)
    print(f"Pipeline complet (prétraitement + estimateur) -> {MODEL_OUT}")

    info = {"model": name, "seed": tr["seed"], "n_train": int(len(X)),
            "train_seconds": round(seconds, 3), "hyperparameters": tr["models"][name]}
    resolve(INFO_OUT).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
