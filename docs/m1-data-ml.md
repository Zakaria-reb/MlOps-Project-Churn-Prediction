# M1 — Data & Model Lifecycle

## Démarrage rapide (PowerShell, Python 3.12)
    python -m venv .venv ; .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt pytest
    dvc pull                      # récupère le dataset depuis le remote
    dvc repro                     # validate -> preprocess -> train -> evaluate
    dvc metrics show
    python -m pytest tests -q

## Composants
- `contracts/schema.json` : schéma des données (source de vérité de la validation).
- `scripts/ml/` : adaptateurs CLI appelant les fonctions de `src/`.
- `params.yaml` : seeds, split, hyperparamètres, seuil, MLflow.
- `dvc.yaml` / `dvc.lock` : pipeline reproductible.
- MLflow : `compare_models`, `register_candidate` (alias `candidate`), `alias`, `trace`.

## Limites connues
- `SeniorCitizen` est ignorée par le modèle V0 (héritage du dépôt d'origine).
- La validation de schéma ne détecte pas un empoisonnement sémantique.
- `model.joblib` est un pickle : ne charger que des artefacts de provenance vérifiée (SHA-256 du manifeste).
- MinIO/MLflow en localhost ne sont pas joignables depuis les autres PC ni la CI.
- Les seuils de qualité (F1, recall, ROC-AUC) sont à calibrer sur la baseline.
