# MLOps & MLSecOps : Telco Customer Churn

Pipeline MLOps reproductible, tracé et sécurisé côté données, construit sur le projet open source
[ML-Churn-Predictor](https://github.com/ashbix23/ML-Churn-Predictor) (prédiction du churn d'un opérateur télécom).

> Ce README décrit l'état d'avancement du **Membre 1 (Données & cycle de vie du modèle)**.
> Les parties serving/API, CI/CD, monitoring et sécurité d'exécution relèvent des autres membres.

## Sommaire

1. [Objectif](#1-objectif)
2. [Le dataset](#2-le-dataset)
3. [Le pipeline ML](#3-le-pipeline-ml)
4. [Résultats de la baseline V0](#4-résultats-de-la-baseline-v0)
5. [Architecture MLOps](#5-architecture-mlops)
6. [Structure du dépôt](#6-structure-du-dépôt)
7. [Installation](#7-installation)
8. [Utilisation pas à pas](#8-utilisation-pas-à-pas)
9. [Validation des données et contrats](#9-validation-des-données-et-contrats)
10. [DVC : versionnement et pipeline](#10-dvc--versionnement-et-pipeline)
11. [Stockage distant S3 (RustFS)](#11-stockage-distant-s3-rustfs)
12. [MLflow : tracking et Model Registry](#12-mlflow--tracking-et-model-registry)
13. [MLSecOps : sécurité des données et du modèle](#13-mlsecops--sécurité-des-données-et-du-modèle)
14. [Tests](#14-tests)
15. [Workflow Git](#15-workflow-git)
16. [Problèmes rencontrés et solutions](#16-problèmes-rencontrés-et-solutions)
17. [Limites connues](#17-limites-connues)
18. [Reste à faire](#18-reste-à-faire)
19. [Interfaces pour les autres membres](#19-interfaces-pour-les-autres-membres)

---

## 1. Objectif

Prédire quels clients vont résilier leur abonnement (**churn**), puis encadrer tout le cycle de vie du modèle avec des pratiques MLOps (versionnement, reproductibilité, traçabilité, registre de modèles) et MLSecOps (intégrité des données, détection de fuite et de contamination, provenance du modèle).

Principe directeur : **ne jamais entraîner ni promouvoir un modèle dont on ne peut pas prouver l'origine** (code, données, paramètres, résultats).

---

## 2. Le dataset

**Telco Customer Churn** (IBM / Kaggle) : https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Fichier : `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Il n'est **pas** versionné dans Git (suivi par DVC).

| Caractéristique | Valeur |
|---|---|
| Lignes | 7 043 clients |
| Colonnes | 21 |
| Cible | `Churn` (Yes / No) |
| Taux de churn | 26,54 % (déséquilibre modéré : 73,5 % No / 26,5 % Yes) |
| Valeurs vides | 11 lignes avec `TotalCharges` vide (clients avec `tenure = 0`) |
| Lignes après nettoyage | 7 032 |
| SHA-256 de référence | `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` |
| Version DVC (md5) | `0f9de68e012bd3aed5fa7cdc9fc421af` |

### Colonnes

| Groupe | Colonnes |
|---|---|
| Identifiant | `customerID` (jamais utilisé comme variable du modèle) |
| Profil client | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| Ancienneté | `tenure` (0 à 72 mois, médiane 29) |
| Services téléphone / internet | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Contrat et paiement | `Contract`, `PaperlessBilling`, `PaymentMethod` |
| Facturation | `MonthlyCharges` (18,25 à 118,75, moyenne 64,76), `TotalCharges` |
| Cible | `Churn` |

### Ce que montre le dataset

- Le churn dépend fortement du **type de contrat** : 42,7 % en `Month-to-month`, 11,3 % en `One year`, 2,8 % en `Two year`.
- Les clients récents (faible `tenure`) résilient davantage.
- L'absence de `OnlineSecurity` et de `TechSupport` est associée à plus de churn.

### Particularités à connaître

- `TotalCharges` est lu comme texte à cause de valeurs `" "` : conversion numérique puis suppression de ces 11 lignes.
- Les valeurs `No internet service` / `No phone service` sont des catégories à part entière (autorisées par le schéma).
- **22 lignes sont identiques hors `customerID`** (clients différents au profil identique). Elles sont conservées avec un avertissement : ce ne sont pas des doublons à supprimer, mais elles ont motivé une détection de contamination basée sur l'identifiant (voir §13).
- `SeniorCitizen` est présent dans les données mais **ignoré par la V0** (rôle `ignored_by_v0` dans le schéma), comme dans le projet d'origine.
- Licence : à vérifier auprès de la source Kaggle (non fournie dans le dépôt).

---

## 3. Le pipeline ML

### 3.1 Étapes

```
CSV brut ──► validation ──► nettoyage ──► split 3 lots ──► entraînement ──► évaluation
             (schéma)       (TotalCharges)  train/test/CT    (XGBoost)       (métriques + graphiques)
```

### 3.2 Nettoyage (`src/preprocess.py`)

1. `TotalCharges` converti en numérique, lignes non convertibles supprimées.
2. `Churn` encodé : `Yes` → 1, `No` → 0.
3. `customerID` conservé dans les fichiers de split pour l'audit, **exclu de l'entraînement**.

### 3.3 Split en trois lots (`split_three_way`)

Stratifié sur la cible, seed 42.

| Lot | Lignes | Churn | Rôle |
|---|---|---|---|
| `train` | 4 781 | 26,58 % | Entraînement |
| `test` | 1 407 | 26,58 % | Évaluation finale, identique à la baseline d'origine (métriques comparables) |
| `ct_reserve` | 844 | 26,54 % | Lot réservé pour le réentraînement continu, **jamais** utilisé pour la V0 |

Le test est isolé en premier avec les mêmes paramètres que `split_data` d'origine ; le lot `ct_reserve` est ensuite prélevé dans le reste.

### 3.4 Features (`src/features.py`)

`ColumnTransformer` + `Pipeline` scikit-learn, encapsulé avec le modèle (le prétraitement voyage avec le modèle) :

| Type | Colonnes | Transformation |
|---|---|---|
| Numériques (3) | `tenure`, `MonthlyCharges`, `TotalCharges` | `StandardScaler` |
| Catégorielles (15) | `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`, `PaymentMethod` | `OrdinalEncoder` (catégorie inconnue → -1) |

Soit 18 variables en entrée du classifieur.

### 3.5 Modèles (`src/train.py`)

Le projet d'origine compare quatre modèles par validation croisée stratifiée (5 plis, ROC-AUC) :

| Modèle | Réglages clés |
|---|---|
| Logistic Regression | `class_weight=balanced`, `max_iter=1000` |
| Random Forest | 200 arbres, `class_weight=balanced` |
| Gradient Boosting | 200 arbres, `learning_rate=0.05`, `max_depth=4` |
| XGBoost | 200 arbres, `learning_rate=0.05`, `max_depth=4`, `scale_pos_weight=3` |

**Dans ce dépôt**, le modèle de la V0 est choisi dans `params.yaml` (clé `training.model`), actuellement **XGBoost**. Les hyperparamètres viennent de `params.yaml` et `compare_models.py` permet de comparer les candidats via MLflow.

> Le README d'origine annonçait la régression logistique comme meilleure. La baseline reproduite ici est celle du pipeline versionné (XGBoost, seuil 0,5) : ses résultats sont donnés ci-dessous.

### 3.6 Évaluation

Seuil de décision 0,5. Métriques : F1, recall, precision, ROC-AUC, average precision, matrice de confusion. Graphiques : matrice de confusion, courbe ROC, courbe précision-rappel. Un explicabilité SHAP existe dans `src/explain.py` (héritée du projet d'origine).

---

## 4. Résultats de la baseline V0

Jeu de test : 1 407 clients. Modèle : XGBoost. Protocole : *holdout stratifié, seed=42, test_size=0.2, ct_reserve_size=0.15, seuil=0.5*.

| Métrique | Valeur |
|---|---|
| ROC-AUC | **0,8327** |
| Recall (churn) | **0,7968** |
| F1 | 0,6125 |
| Precision | 0,4975 |
| Average precision | ≈ 0,649 |

Matrice de confusion : **TN 732, FP 301, FN 76, TP 298**.

Lecture : le modèle détecte environ 80 % des clients qui partent (recall élevé grâce à `scale_pos_weight`), au prix d'une precision d'environ 50 % : un client signalé sur deux part réellement. C'est cohérent avec un usage de ciblage de campagnes de rétention où rater un départ coûte plus cher qu'une fausse alerte.

---

## 5. Architecture MLOps

```
                  ┌──────────────┐
                  │ Git / GitHub │  code, params.yaml, dvc.lock, contrats, métriques
                  └──────┬───────┘
                         │
   CSV ──► DVC ──► validate ► preprocess ► train ► evaluate ──► models/model.joblib
            │                                                     metrics/metrics.json
            ▼                                                           │
    RustFS (S3 local)                                                   ▼
    stockage des données                                   MLflow (SQLite + artefacts)
    et artefacts DVC                                        run + Model Registry
                                                            alias: candidate → champion
                                                                        │
                                                                        ▼
                                                       contracts/model_manifest.json
```

| Outil | Rôle |
|---|---|
| Git / GitHub | Versionnement du code, PR vers `develop` |
| DVC | Versionnement des données et du pipeline, reproductibilité |
| RustFS (S3) | Remote DVC compatible S3, lancé avec Docker |
| MLflow | Suivi des expériences, registre de modèles, alias |
| pytest | Tests automatisés |
| Contrats JSON | Schéma des données, exemple de requête, manifeste du modèle |

---

## 6. Structure du dépôt

```
.
├── app.py                         # Application Streamlit (héritée du projet d'origine)
├── run_pipeline.py                # Script d'origine (baseline)
├── params.yaml                    # Tous les paramètres (split, modèle, seuil, MLflow)
├── dvc.yaml / dvc.lock            # Pipeline DVC et versions exactes
├── requirements.txt               # Dépendances verrouillées
├── contracts/
│   ├── schema.json                # Contrat des données (types, valeurs, bornes, rôles)
│   ├── sample_request.json        # Exemple de requête pour l'API
│   ├── dataset_provenance.json    # Source, taille, hash du dataset
│   ├── dataset_reference.json     # Empreinte SHA-256 de référence
│   └── model_manifest.json        # Identité et empreinte du modèle enregistré
├── data/
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc   # Pointeur DVC (le CSV n'est pas dans Git)
│   ├── validated/                 # Sortie de validate (généré)
│   └── processed/                 # train.csv, test.csv, ct_reserve.csv (généré)
├── models/                        # model.joblib, train_info.json (générés, suivis par DVC)
├── metrics/                       # metrics.json et plots/ (générés)
├── src/
│   ├── data_validation.py         # Validation selon le schéma
│   ├── preprocess.py              # Nettoyage et splits
│   ├── features.py                # Pipeline de features
│   ├── train.py                   # Modèles candidats
│   ├── evaluate.py / explain.py / predict.py
├── scripts/ml/
│   ├── common.py                  # Paramètres, chemins, Git, hash
│   ├── validate.py                # Stage DVC validate
│   ├── prepare.py                 # Stage DVC preprocess
│   ├── train.py                   # Stage DVC train
│   ├── evaluate.py                # Stage DVC evaluate
│   ├── data_security.py           # init / verify / leakage
│   ├── log_mlflow.py              # Run MLflow + registre + manifeste
│   ├── mlflow_alias.py            # Gestion des alias
│   ├── compare_models.py          # Comparaison de modèles
│   └── trace.py                   # Traçabilité
├── tests/
│   ├── conftest.py                # Données synthétiques conformes au schéma
│   ├── data/                      # test_validation.py, test_security.py
│   └── ml/                        # test_features.py, test_split.py, test_pipeline_outputs.py
├── notebooks/                     # EDA et modélisation (projet d'origine)
└── docs/m1-data-ml.md             # Documentation du Membre 1
```

---

## 7. Installation

Prérequis : Python 3.13 (testé), Git, Docker Desktop (pour RustFS). Commandes données pour **PowerShell / Windows**.

```powershell
git clone https://github.com/Zakaria-reb/MlOps-Project-Churn-Prediction.git
cd MlOps-Project-Churn-Prediction
git checkout develop

python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install pytest
```

Si l'affichage plante avec `UnicodeEncodeError` (console en CP1252) :

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

Récupérer le dataset :
- soit `dvc pull` (si le remote RustFS est démarré et configuré, voir §11) ;
- soit télécharger le CSV depuis Kaggle et le placer dans `data/`, puis `python -m scripts.ml.data_security verify` pour contrôler son intégrité.

---

## 8. Utilisation pas à pas

```powershell
# 1. Exécuter tout le pipeline (ne relance que ce qui a changé)
dvc repro

# 2. Visualiser et contrôler
dvc dag
dvc status
dvc metrics show

# 3. Tests
python -m pytest -q

# 4. Sécurité des données
python -m scripts.ml.data_security verify
python -m scripts.ml.data_security leakage

# 5. MLflow (serveur dans un autre terminal, voir §12)
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
git add dvc.lock metrics/metrics.json ; git commit -m "chore: résultats dvc repro"
python -m scripts.ml.log_mlflow
python -m scripts.ml.mlflow_alias show
```

Changer de modèle ou d'hyperparamètres : modifier `params.yaml`, puis `dvc repro`. DVC ne relance que les stages impactés.

---

## 9. Validation des données et contrats

Objectif : **bloquer le pipeline si les données ne respectent pas le contrat**, avant tout entraînement.

`contracts/schema.json` définit pour chaque colonne : type, valeurs autorisées ou bornes, et rôle (`id`, `feature`, `ignored_by_v0`).

| Contrôle | Règle |
|---|---|
| Colonnes | Toutes présentes, aucune inattendue |
| Catégories | Valeurs dans la liste autorisée (ex. `Contract` ∈ {Month-to-month, One year, Two year}) |
| Numériques | `tenure` 0-120, `MonthlyCharges` 0-500, `TotalCharges` 0-100 000 ou vide |
| Cible | `Churn` ∈ {No, Yes} |
| Taille | au moins 1 000 lignes |
| Taux de churn | entre 5 % et 60 % |
| `TotalCharges` vides | au plus 1 % des lignes |

Sortie attendue : `Validation OK: 7043 lignes, churn=26.54% -> data/validated/churn.csv`.

`sample_request.json` sert de contrat d'entrée pour le futur serving. Des tests vérifient que le schéma est cohérent avec les colonnes réellement utilisées par le modèle.

---

## 10. DVC : versionnement et pipeline

```powershell
dvc init
dvc config core.analytics false
dvc add data/WA_Fn-UseC_-Telco-Customer-Churn.csv
dvc repro
```

DAG :

```
WA_Fn-UseC_-Telco-Customer-Churn.csv.dvc
        │
     validate ──► preprocess ──┬──► train ──► evaluate
                               └──────────────────▲
```

| Stage | Commande | Sorties |
|---|---|---|
| `validate` | `python -m scripts.ml.validate` | `data/validated/churn.csv` |
| `preprocess` | `python -m scripts.ml.prepare` | `data/processed/{train,test,ct_reserve}.csv` |
| `train` | `python -m scripts.ml.train` | `models/model.joblib`, `models/train_info.json` |
| `evaluate` | `python -m scripts.ml.evaluate` | `metrics/metrics.json`, `metrics/plots/` |

À committer dans Git : `dvc.yaml`, `dvc.lock`, `metrics/metrics.json`, le pointeur `.csv.dvc`, les `.gitignore` générés. À **ne pas** committer : le CSV, `data/processed`, `data/validated`, `models/model.joblib`.

`metrics.json` contient aussi la **traçabilité** : `git_sha`, `git_branch`, `git_dirty_code`, `dataset_version` et `protocol`.

---

## 11. Stockage distant S3 (RustFS)

MinIO n'est plus distribué (binaires retirés, projet archivé). **RustFS**, compatible S3, a été retenu et lancé avec Docker.

> Docker Hub a échoué sur ce poste (`TLS handshake timeout` vers CloudFront) : l'image est tirée depuis **GHCR**.

```powershell
docker pull ghcr.io/rustfs/rustfs:1.0.1-glibc
docker volume create rustfs-data

docker run -d --name rustfs --restart unless-stopped `
  -p 9000:9000 -p 9001:9001 `
  -v rustfs-data:/data `
  -e RUSTFS_ACCESS_KEY="<utilisateur>" `
  -e RUSTFS_SECRET_KEY="<mot-de-passe-robuste>" `
  -e RUSTFS_ADDRESS=":9000" `
  -e RUSTFS_CONSOLE_ADDRESS=":9001" `
  -e RUSTFS_CONSOLE_ENABLE=true `
  ghcr.io/rustfs/rustfs:1.0.1-glibc /data
```

- API S3 : `http://localhost:9000` ; console : `http://localhost:9001`.
- Vérifier : `docker ps`.
- Les identifiants se placent dans `.dvc/config.local` (non versionné) ou en variables d'environnement, **jamais** dans `.dvc/config`.

```powershell
dvc remote modify --local <nom_du_remote> access_key_id "<utilisateur>"
dvc remote modify --local <nom_du_remote> secret_access_key "<mot-de-passe>"
dvc push
dvc pull
```

---

## 12. MLflow : tracking et Model Registry

### 12.1 Serveur local

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Interface : http://127.0.0.1:5000. `mlflow.db` et `mlartifacts/` sont locaux et doivent être dans `.gitignore`.

Paramètres dans `params.yaml` :

```yaml
mlflow:
  tracking_uri: http://127.0.0.1:5000
  experiment_candidates: churn-candidates
  experiment_comparison: churn-model-comparison
  registered_model: churn-model
```

### 12.2 `log_mlflow.py`

1. **Garde-fous** : refuse de s'exécuter si le code, `dvc.lock` ou `metrics.json` ne sont pas commités, ou si `dvc status` signale un écart (sauf `--allow-dirty`, déconseillé).
2. **Run** `candidate-<modèle>-<sha>` : paramètres, métriques, artefacts de provenance (`metrics.json`, `params.yaml`, `dvc.lock`, `schema.json`, `train_info.json`), graphiques, fichier exact du modèle, modèle MLflow avec exemple d'entrée.
3. **Enregistrement** dans le registre `churn-model` avec tags : `git_sha`, `git_branch`, `dataset_version`, `dvc_lock_sha256`, `model_sha256`, `stage`.
4. **Alias** `candidate`. Le script ne promeut **jamais** en `champion`.
5. **Manifeste** `contracts/model_manifest.json`.
6. **Idempotence** : si un modèle avec les mêmes `model_sha256`, `dvc_lock_sha256` et `dataset_version` existe déjà, le script réutilise cette version au lieu d'en créer une autre.

Sérialisation : MLflow 3 utilise skops et exige une liste blanche de types : seuls `xgboost.core.Booster` et `xgboost.sklearn.XGBClassifier` sont déclarés de confiance.

### 12.3 État du registre

```
python -m scripts.ml.mlflow_alias show
v1  alias=['candidate']  f1-run=22e2502f  git=249be10
```

Test d'idempotence réalisé : relancer `log_mlflow` affiche `Modèle IDENTIQUE déjà enregistré : churn-model v1. Aucune nouvelle version créée.`

### 12.4 Manifeste du modèle

`contracts/model_manifest.json` : nom, version MLflow, run id, alias, chemin du modèle, **SHA-256** (`54d759193271…`), format de sérialisation (joblib/pickle : à ne charger que si la provenance est vérifiée), commit Git, version du dataset, hash de `dvc.lock`, métriques, protocole, date UTC, versions des bibliothèques (Python, scikit-learn, xgboost, pandas, numpy, joblib, mlflow).

---

## 13. MLSecOps : sécurité des données et du modèle

Script : `scripts/ml/data_security.py`.

```powershell
python -m scripts.ml.data_security init      # crée contracts/dataset_reference.json
python -m scripts.ml.data_security verify    # compare le CSV à la référence
python -m scripts.ml.data_security leakage   # fuite de cible et contamination
```

| Menace | Contrôle en place | Résultat |
|---|---|---|
| Altération / empoisonnement du fichier | SHA-256 de référence, `verify`, test pytest | `Provenance OK` |
| Fuite de la cible | AUC de chaque variable seule (validation croisée) | max 0,7406 (`tenure`), `Contract` 0,7320 : aucune variable suspecte |
| Contamination entre lots | Comparaison par `customerID` entre train, test et ct_reserve | 0 ligne commune |
| Identifiant utilisé comme feature | `customerID` exclu de l'entraînement, testé | OK |
| Modèle non fiable | Manifeste avec SHA-256, garde-fous de traçabilité, liste blanche skops | En place |

**Incident détecté puis corrigé.** Une première version signalait 9 lignes communes entre lots. Cause : des clients distincts au profil identique (22 lignes identiques hors `customerID`) étaient comptés comme des fuites. Correction : conservation de `customerID` dans les splits pour l'audit, détection basée sur l'identifiant, exclusion de `customerID` de l'entraînement, test adapté. Après correction : 0 ligne commune, 32 tests verts, pipeline relancé.

---

## 14. Tests

```powershell
python -m pytest -q
```

Résultat actuel : **32 passed**.

| Fichier | Vérifie |
|---|---|
| `tests/data/test_validation.py` | Acceptation d'un jeu valide, rejet des colonnes manquantes, valeurs interdites, bornes, règles du dataset |
| `tests/data/test_security.py` | Schéma cohérent avec les features, absence d'identifiant dans les fichiers de sortie, empreinte du dataset |
| `tests/ml/test_split.py` | Aucun chevauchement, couverture complète, stratification, déterminisme, test identique à la baseline, lot CT vide si taille 0 |
| `tests/ml/test_features.py` | Pipeline de features |
| `tests/ml/test_pipeline_outputs.py` | Sorties du pipeline |

`conftest.py` génère un DataFrame synthétique conforme au schéma : aucun test ne dépend de données réelles, sauf ceux qui sont ignorés (`skip`) si le pipeline n'a pas été exécuté ou si le CSV est absent.

---

## 15. Workflow Git

```
main  ◄── develop  ◄── feature/data-validation
                  ◄── feature/dvc
                  ◄── feature/mlflow
                  ◄── feature/data-security
```

- Une branche `feature/*` par sujet, PR vers `develop`, **merge commit** (pas de squash).
- Messages de commit au format `feat(...)`, `fix(...)`, `build(...)`, `chore(...)`.
- Ajouter les fichiers **explicitement** (`git add <fichiers>`), jamais `git add .` : le dossier `data/` et les fichiers générés ne doivent pas partir sur GitHub.

| PR | Sujet | État |
|---|---|---|
| #1 | Import de la baseline d'origine | Fusionnée |
| #2 | Data validation | Fusionnée |
| #3 | DVC | Fusionnée |
| #4 | Remote S3 RustFS | Fusionnée |
| #5 | MLflow | Fusionnée |
| - | `feature/data-security` | Branche poussée, PR à créer |

---

## 16. Problèmes rencontrés et solutions

| Problème | Cause | Solution |
|---|---|---|
| `UnicodeEncodeError` | Console PowerShell en CP1252 | Forcer UTF-8 (`PYTHONIOENCODING`) |
| `No module named pytest` | Absent de `requirements.txt` | `pip install pytest` |
| `git add` échoue (`pathspec ... did not match`) | Fichiers cités inexistants (`pytest.ini`, `.gitattributes`, `reports/.gitignore`) : Git annule toute la commande | Adapter la liste aux fichiers réels (`Get-ChildItem`, `git status --short`) |
| `commit` / `push` « sans effet » | Rien n'était en staging à cause de l'erreur précédente | Corriger le `git add`, vérifier avec `git status` |
| MinIO : `410 Gone` | Projet archivé, binaires retirés | Utiliser RustFS |
| `docker pull` : `TLS handshake timeout` | Téléchargement des couches via CloudFront bloqué | Image depuis `ghcr.io` |
| `log_mlflow` : « code non commités » | Garde-fou de traçabilité | Committer d'abord le code et les résultats de `dvc repro` |
| `mlflow_alias show` : modèle introuvable | Aucun modèle enregistré, ou `MLFLOW_TRACKING_URI` non défini | Lancer `log_mlflow`, définir l'URI |
| Version v2 en double | Absence d'idempotence | Contrôle des empreintes avant enregistrement |
| 9 lignes communes entre lots | Détection par contenu sur des profils identiques | Détection par `customerID` |
| Tests en échec après correction | Test exigeant l'absence de `customerID` dans les splits | Test aligné sur la nouvelle règle (exclu de l'entraînement) |

---

## 17. Limites connues

- **Empoisonnement sémantique non détecté** : un hash prouve que le fichier n'a pas changé depuis la référence, pas que son contenu est sain (étiquettes truquées valides au schéma, ou empoisonnement antérieur à la référence).
- **Pickle** : `model.joblib` est un fichier pickle. Il ne doit être chargé qu'après vérification de son SHA-256 contre le manifeste.
- **22 lignes identiques hors `customerID`** conservées volontairement.
- **Précision modérée** (~0,50) au seuil 0,5 : le seuil n'est pas optimisé selon un coût métier.
- **Infrastructure locale** : MLflow (SQLite) et RustFS tournent sur un poste, sans authentification.
- Écart de tests entre le guide initial (45) et le dépôt (32) à expliquer.
- Licence du dataset non vérifiée.

---

## 18. Reste à faire

- [ ] Créer et fusionner la PR `feature/data-security`.
- [ ] Test négatif de provenance : modifier temporairement le CSV, vérifier l'échec de `verify`, restaurer.
- [ ] Expliquer l'écart des tests (32 contre 45).
- [ ] Vérifier `.gitignore` : `mlflow.db`, `mlflow.db-*`, `mlartifacts/`, `.venv/`, `__pycache__/`.
- [ ] Retirer tout secret des fichiers versionnés et changer les identifiants RustFS de test.
- [ ] Finaliser `docs/m1-data-ml.md`, tag de version.
- [ ] Promotion `candidate` → `champion` après validation explicite.
- [ ] Piste MLSecOps : scan du modèle (ModelScan), signature (cosign), test adversarial.

---

## 19. Interfaces pour les autres membres

| Besoin | Où le trouver |
|---|---|
| Charger le modèle | Registre MLflow `churn-model` (alias `candidate` puis `champion`) ou `models/model.joblib` via `dvc pull`, après vérification du SHA-256 du manifeste |
| Valider les requêtes de l'API | `contracts/schema.json` |
| Tester l'API | `contracts/sample_request.json` |
| Vérifier l'identité du modèle | `contracts/model_manifest.json` |
| Simuler du nouveau trafic / dérive | `data/processed/ct_reserve.csv` |
| Reproduire les résultats | `dvc repro` puis `python -m pytest -q` |

Format d'entrée du modèle : les 18 variables listées au §3.4 (sans `customerID`, `SeniorCitizen` ni `Churn`), avec `TotalCharges` numérique.

---

## Crédits

- Projet d'origine : [ashbix23/ML-Churn-Predictor](https://github.com/ashbix23/ML-Churn-Predictor).
- Dataset : IBM Telco Customer Churn, via [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
- Industrialisation MLOps / MLSecOps (Membre 1) : Zakaria-reb.
