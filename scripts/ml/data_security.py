
"""Contrôles de sécurité des données : provenance, leakage et contamination."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.ml.common import ROOT, load_params, resolve, sha256_file

REFERENCE = "contracts/dataset_reference.json"
PROVENANCE = "contracts/dataset_provenance.json"
SCHEMA = "contracts/schema.json"

SPLITS = ("train", "test", "ct_reserve")
LEAKAGE_THRESHOLD = 0.90


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def init() -> int:
    """Crée une référence de sécurité après vérification de la provenance initiale."""
    data = load_params()["data"]
    raw = resolve(data["raw_path"])
    provenance_path = resolve(PROVENANCE)
    reference_path = resolve(REFERENCE)

    if not raw.exists():
        print(f"ERREUR : dataset introuvable : {raw}", file=sys.stderr)
        return 1

    if not provenance_path.exists():
        print("ERREUR : référence initiale dataset_provenance.json absente.",
              file=sys.stderr)
        return 1

    expected = load_json(provenance_path)["sha256"].lower()
    actual = sha256_file(raw).lower()

    if actual != expected:
        print("PROVENANCE ECHOUEE : le CSV ne correspond pas à la référence initiale.",
              file=sys.stderr)
        return 1

    if reference_path.exists():
        existing = load_json(reference_path)
        if existing.get("sha256", "").lower() != actual:
            print("ERREUR : une référence différente existe déjà. "
                  "Ne pas l'écraser automatiquement.", file=sys.stderr)
            return 1
        print("Référence déjà initialisée et identique.")
        return 0

    df = pd.read_csv(raw)
    reference = {
        "dataset": "Telco Customer Churn",
        "file": data["raw_path"],
        "sha256": actual,
        "rows": len(df),
        "columns": len(df.columns),
        "reference_source": PROVENANCE,
    }

    reference_path.parent.mkdir(parents=True, exist_ok=True)
    reference_path.write_text(
        json.dumps(reference, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Référence créée : {REFERENCE}")
    print(f"SHA-256 : {actual}")
    return 0


def verify() -> int:
    """Compare le SHA-256 actuel à la référence de sécurité."""
    reference_path = resolve(REFERENCE)

    if not reference_path.exists():
        print("ERREUR : exécuter init avant verify.", file=sys.stderr)
        return 1

    reference = load_json(reference_path)
    raw = resolve(reference["file"])

    if not raw.exists():
        print(f"ERREUR : dataset introuvable : {raw}", file=sys.stderr)
        return 1

    expected = reference["sha256"].lower()
    actual = sha256_file(raw).lower()

    if actual != expected:
        print("PROVENANCE ECHOUEE")
        print(f"SHA-256 attendu : {expected}")
        print(f"SHA-256 obtenu  : {actual}")
        return 1

    print("Provenance OK")
    print(f"SHA-256 : {actual}")
    return 0


def row_fingerprints(df: pd.DataFrame) -> set[str]:
    """Retourne les identifiants clients présents dans un lot."""
    if "customerID" not in df.columns:
        raise ValueError("Colonne customerID absente : audit impossible.")

    return set(df["customerID"].dropna().astype(str))



def check_contamination(
    parts: dict[str, pd.DataFrame],
) -> tuple[bool, int]:
    """Détecte les lignes identiques entre les lots."""
    fingerprints = {
        name: row_fingerprints(df)
        for name, df in parts.items()
    }

    total_common = 0
    names = list(fingerprints)

    for i, left in enumerate(names):
        for right in names[i + 1:]:
            common = fingerprints[left] & fingerprints[right]
            print(f"{left} / {right} : {len(common)} ligne(s) commune(s)")
            total_common += len(common)

    return total_common == 0, total_common


def single_feature_auc(
    df: pd.DataFrame,
    feature: str,
) -> float:
    """AUC en validation croisée avec une seule variable."""
    X = df[[feature]]
    y = df["Churn"]

    numeric = pd.api.types.is_numeric_dtype(X[feature])

    if numeric:
        transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    else:
        transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])

    model = Pipeline([
        ("preprocessor", ColumnTransformer([
            ("feature", transformer, [feature]),
        ])),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(
        model, X, y, cv=cv, method="predict_proba"
    )[:, 1]

    return float(roc_auc_score(y, probabilities))


def leakage() -> int:
    """Analyse les AUC individuelles et les intersections entre les lots."""
    params = load_params()
    processed = resolve(params["data"]["processed_dir"])

    parts = {}
    for name in SPLITS:
        path = processed / f"{name}.csv"
        if not path.exists():
            print(
                f"ERREUR : {path} absent. Exécuter d'abord dvc repro.",
                file=sys.stderr,
            )
            return 1
        parts[name] = pd.read_csv(path)

    for name, df in parts.items():
        if "Churn" not in df.columns:
            print(f"ERREUR : cible Churn absente de {name}.csv",
                  file=sys.stderr)
            return 1

    clean, common_count = check_contamination(parts)
    combined = pd.concat(parts.values(), ignore_index=True)

    schema = load_json(resolve(SCHEMA))
    features = [
    name for name, metadata in schema["columns"].items()
    if metadata["role"] == "feature" and name in combined.columns
]

    if not features:
        print("ERREUR : aucune variable feature trouvée.", file=sys.stderr)
        return 1

    scores = {}
    for feature in features:
        try:
            scores[feature] = single_feature_auc(combined, feature)
        except Exception as exc:
            print(f"AVERTISSEMENT : AUC impossible pour {feature} : {exc}")

    if not scores:
        print("ERREUR : aucune AUC calculée.", file=sys.stderr)
        return 1

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_feature, best_auc = ranked[0]

    print("\nAUC par variable (validation croisée) :")
    for feature, auc in ranked:
        print(f"{feature:<22} AUC = {auc:.4f}")

    print(f"\nAUC maximale : {best_auc:.4f} ({best_feature})")
    print(f"Lignes communes entre lots : {common_count}")

    leakage_found = best_auc >= LEAKAGE_THRESHOLD
    if leakage_found or not clean:
        print("ALERTE : fuite potentielle ou contamination détectée.")
        return 1

    print("Aucune fuite evidente detectee")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=["init", "verify", "leakage"],
    )
    args = parser.parse_args(argv)

    if args.command == "init":
        return init()
    if args.command == "verify":
        return verify()
    return leakage()


if __name__ == "__main__":
    sys.exit(main())
