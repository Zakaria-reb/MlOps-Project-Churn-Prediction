"""Stage DVC `evaluate` : métriques JSON + graphiques sur le test final."""
from __future__ import annotations

import json
import math
import sys
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre : plt.show() ne bloque pas (Windows, CI)

import pandas as pd
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)

from scripts.ml.common import dataset_version, git_info, load_params, resolve
from src.evaluate import plot_all
from src.preprocess import TARGET_COL

METRICS_OUT = "metrics/metrics.json"
PLOTS_DIR = "metrics/plots"


def compute_metrics(y_true, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "f1": f1_score(y_true, pred),
        "recall": recall_score(y_true, pred),
        "precision": precision_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "avg_precision": average_precision_score(y_true, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main() -> int:
    warnings.filterwarnings("ignore", category=UserWarning)
    params = load_params()
    threshold = params["evaluation"]["threshold"]

    test = pd.read_csv(resolve(params["data"]["processed_dir"]) / "test.csv")
    X, y = test.drop(columns=[TARGET_COL]), test[TARGET_COL]

    # Désérialisation : uniquement un modèle que NOUS avons produit (joblib = pickle).
    pipeline = joblib.load(resolve("models/model.joblib"))
    prob = pipeline.predict_proba(X)[:, 1]

    m = compute_metrics(y, prob, threshold)
    for k, v in m.items():
        if isinstance(v, float) and not math.isfinite(v):
            raise SystemExit(f"Métrique non finie: {k}={v}")

    split = params["split"]
    metrics = {
        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()},
        "n_test": int(len(test)),
        "threshold": threshold,
        "model": params["training"]["model"],
        "dataset_version": dataset_version(resolve(params["data"]["raw_path"])),
        "protocol": (
            f"holdout stratifié, seed={split['seed']}, test_size={split['test_size']}, "
            f"ct_reserve_size={split['ct_reserve_size']}, seuil={threshold}"
        ),
        **git_info(),
    }
    out = resolve(METRICS_OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    plot_all(pipeline, X, y, save_dir=resolve(PLOTS_DIR))
    print(f"f1={m['f1']:.4f} recall={m['recall']:.4f} roc_auc={m['roc_auc']:.4f} -> {METRICS_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
