# Customer Churn Prediction — SecMLOps

Projet académique d'industrialisation et de sécurisation du cycle de vie d'un modèle de prédiction du désabonnement des clients télécoms. Il s'appuie sur le projet open source [ML-Churn-Predictor](https://github.com/ashbix23/ML-Churn-Predictor) et le jeu de données [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

**École :** ENSA El Jadida — 3e année du cycle ingénieur, option Big Data  
**Module :** SecMLOps — Année universitaire 2026–2027  
**Encadrante :** Mme Laila HAMZA  
**Équipe :** Zahra CHOKRI, Majda RAZZOUK, Amina SAOUD, Zakaria REBBAH.

## 1. Objectif

Prédire le risque de churn et mettre en place une chaîne ML reproductible, traçable, testée et sécurisée, de la préparation des données jusqu'à la supervision du modèle servi. Le projet sépare l'entraînement, la livraison, l'inférence et la décision de promotion pour éviter qu'un modèle non vérifié ou moins performant remplace automatiquement le modèle en service.

## 2. Architecture

```mermaid
flowchart TD
    Data["Dataset Telco"] --> DVC["Validation et pipeline DVC"]
    RustFS["RustFS : stockage DVC compatible S3"] <--> DVC
    DVC --> Train["Préparation, entraînement XGBoost et évaluation"]
    Train --> MLflow["MLflow : tracking et registre"]
    Train --> Artifact["Modèle Joblib et manifeste SHA-256"]
    MLflow --> Artifact
    Artifact --> API["FastAPI : contrôle d'intégrité et prédiction"]
    UI["Streamlit"] --> API
    API --> Prom["Prometheus"]
    Probe["Blackbox Exporter"] --> Prom
    API --> Probe
    Data --> Drift["Evidently : dérive des entrées"]
    Drift --> Prom
    Integrity["Exporteur de sécurité"] --> Prom
    Artifact --> Integrity
    Prom --> Grafana["Grafana"]
    Prom --> Alerts["Alertmanager"]
    Drift --> CT["CT conditionnel"]
    Integrity --> CT
    CT --> Gate["Quality Gate CT"]
    Gate --> MLflow
    Gate --> Review["Décision de promotion contrôlée"]
    Git["GitHub Actions : qualité, tests et sécurité"] --> Train
    Git --> API
```

| Domaine | Technologies et responsabilités |
| --- | --- |
| Données et ML | Pandas, scikit-learn, XGBoost, DVC, RustFS, MLflow |
| CI et livraison | GitHub Actions, Ruff, Pytest, Quality Gate, GHCR (publication locale) |
| Serving | FastAPI, Streamlit, Docker, Docker Compose |
| Orchestration | Kubernetes, Minikube, Kustomize, Calico, Metrics Server |
| Supervision | Prometheus, Grafana, Alertmanager, Blackbox Exporter, Evidently |
| MLSecOps | Contrats de données, SHA-256, contrôles de fuite, API key, Bandit, Gitleaks, pip-audit, Trivy (scan local), contrôle de promotion |

## 3. Données et modèle

Le dataset comporte 7 043 clients et 21 colonnes. La variable cible est `Churn` (Yes/No), avec un taux de churn d'environ 26,54 %. Après nettoyage des 11 lignes dont `TotalCharges` est manquant, 7 032 observations sont conservées.

Le modèle utilise 18 variables explicatives. L'identifiant `customerID` est conservé pour l'audit des lots mais exclu de l'entraînement ; `SeniorCitizen` n'est pas utilisé dans la baseline. Le prétraitement est encapsulé avec le modèle.

| Lot | Observations | Utilisation |
| --- | ---: | --- |
| Entraînement | 4 781 | Apprentissage de la baseline |
| Test final | 1 407 | Évaluation finale, exclu de la sélection CT |
| Réserve CT | 844 | Simulation de nouvelles données et réentraînement |

La séparation est stratifiée avec une graine de 42. DVC versionne les données et les artefacts, tandis que Git versionne le code, les paramètres, les contrats, le verrou du pipeline et les métriques publiées.

### Performances de la baseline

Résultats documentés de XGBoost sur le test final, au seuil de décision 0,5 :

| Indicateur | Valeur |
| --- | ---: |
| ROC-AUC | 0,8327 |
| Recall (churn) | 0,7968 |
| F1-score | 0,6125 |
| Précision | 0,4975 |

Ces résultats décrivent la baseline documentée, pas une mesure de performance en production. Les métriques de référence du dépôt sont consultables dans [metrics/metrics.json](metrics/metrics.json).

## 4. Structure du dépôt

```text
.
├── .github/workflows/          # CI, livraison locale et contrôles de sécurité
├── api/                        # FastAPI, authentification, métriques, inférence
├── app.py                      # Client Streamlit
├── contracts/                  # Schémas, provenance, manifeste et requête exemple
├── continuous_training/       # Challenger, scheduler, quality gate, MLflow, promotion
├── data/                       # Pointeurs DVC et données locales
├── docs/                       # Documentation technique
├── k8s/                        # Base, overlays staging/production et labs Kubernetes
├── metrics/                    # Métriques et résultats du pipeline
├── models/                     # Artefacts du modèle (récupérés via DVC)
├── monitoring/                 # Prometheus, Grafana, Evidently, exporters et alertes
├── notebooks/                  # Exploration et modélisation
├── scripts/ml/                 # Étapes DVC, traçabilité, sécurité et quality gate CI
├── security/                   # Vérification d'intégrité et exporter de sécurité
├── src/                        # Prétraitement, features, entraînement, évaluation
├── tests/                      # Tests données, ML, API et Kubernetes
├── Dockerfile                  # Image FastAPI
├── Dockerfile.streamlit        # Image Streamlit
├── docker-compose.yml          # Profils serving, tracking et monitoring
├── docker-compose.monitoring.yml
├── docker-compose.real-api.yml # Extension supervision API réelle
├── docker-compose.ct-mlflow.yml
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── requirements*.txt
└── README.md
```

## 5. Installation

Prérequis : Git, Python 3.13 pour l'environnement local de référence, Docker Desktop et Docker Compose. La CI utilise Python 3.12. Minikube et kubectl sont nécessaires pour les exercices Kubernetes.

Les commandes ci-dessous utilisent PowerShell sous Windows.

```powershell
git clone https://github.com/Zakaria-reb/MlOps-Project-Churn-Prediction.git
cd MlOps-Project-Churn-Prediction

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-api.txt pytest httpx2
python -m pip install "dvc[s3]"
```

Pour retrouver la version intégrée avant publication sur `main`, utiliser `git switch develop` après le clonage. Pour un lancement local de Streamlit sans Docker, installer également `requirements-streamlit.txt`.

### Configuration du stockage et récupération des fichiers

Le remote DVC nommé `storage` utilise un stockage S3 compatible RustFS. L'instance locale doit être disponible et contenir les objets DVC correspondant à la version Git sélectionnée.

```powershell
dvc remote list
# Configurer l'endpoint et les identifiants propres à l'instance autorisée
# dans .dvc/config.local ou au moyen des variables AWS appropriées.
dvc pull
dvc status
```

Un simple clonage Git ne suffit pas à récupérer les données et le modèle DVC. En cas d'absence d'accès au remote, contacter le responsable des artefacts. Le dataset peut être obtenu auprès de sa source, sous réserve de vérification de sa provenance et de sa licence, mais cela ne garantit pas la récupération du modèle officiel exact.

Avant tout chargement du modèle, vérifier son empreinte :

```powershell
$manifest = Get-Content contracts/model_manifest.json -Raw | ConvertFrom-Json
$actual = (Get-FileHash models/model.joblib -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actual -ne $manifest.sha256.ToLowerInvariant()) {
    throw "Le modèle ne correspond pas au manifeste officiel."
}
```

Ne jamais contourner ce contrôle ni recalculer le manifeste pour rendre un artefact d'origine inconnue acceptable.

## 6. Pipeline reproductible et registre de modèles

```powershell
python -m scripts.ml.data_security verify
python -m scripts.ml.data_security leakage
dvc dag
dvc repro
dvc metrics show
```

Le pipeline DVC enchaîne validation, prétraitement, entraînement et évaluation. `dvc repro` est réservé aux expériences de reproduction : il peut régénérer le modèle et les sorties, et ne constitue pas une autorisation de remplacer le modèle servi. Le pipeline n'utilise pas la réserve CT pour entraîner la baseline.

Le serveur MLflow local peut être lancé dans un terminal séparé :

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000
```

Dans un autre terminal, les scripts suivants permettent de journaliser une expérience et de consulter le registre :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python -m scripts.ml.log_mlflow
python -m scripts.ml.mlflow_alias show
```

Le script d'enregistrement demande un état Git et DVC cohérent. Les artefacts et leurs empreintes sont associés à un run et à une version du registre. L'alias `candidate` ne vaut pas autorisation de promotion en production.

## 7. CI/CD et contrôles de sécurité

Les Pull Requests et les mises à jour des branches configurées déclenchent les workflows GitHub Actions :

- **CI :** Ruff, Pytest et ML Quality Gate (F1, Recall et ROC-AUC).
- **Sécurité :** analyse du code Python avec Bandit, détection de secrets et audit des dépendances selon la configuration des workflows.
- **Livraison Docker :** construction et publication réalisées localement lorsque les artefacts résident dans le RustFS local. Le workflow Docker actuel documente ce fonctionnement ; un contrôle vert ne correspond pas à une construction ni à un scan Trivy automatique.

Les images API et Streamlit sont distinctes. Des scans Trivy ont été réalisés localement lors du développement. L'automatisation du build, du scan et de la publication depuis un stockage accessible à la CI reste une amélioration.

## 8. Serving : FastAPI et Streamlit

FastAPI charge le modèle après vérification de son intégrité. Streamlit appelle `/predict` par HTTP sans désérialiser directement le modèle.

| Endpoint | Fonction |
| --- | --- |
| `GET /health` | Vérifier si le processus API fonctionne |
| `GET /ready` | Vérifier si le modèle est prêt à servir |
| `GET /metrics` | Exposer les métriques Prometheus |
| `POST /predict` | Prédire le churn avec authentification par clé API |

### Lancement avec Docker Compose

Après récupération et vérification du modèle :

```powershell
# Créer .env uniquement s'il n'existe pas, puis adapter les valeurs à l'environnement.
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
if (-not $env:CHURN_API_KEY) {
    $env:CHURN_API_KEY = [guid]::NewGuid().ToString("N")
}
docker compose --profile serving up -d --build
docker compose ps
```

- API : http://127.0.0.1:8000
- Documentation API : http://127.0.0.1:8000/docs (si activée)
- Streamlit : http://127.0.0.1:8501

```powershell
curl.exe -i http://127.0.0.1:8000/health
curl.exe -i http://127.0.0.1:8000/ready
curl.exe -i -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -H "X-API-Key: $env:CHURN_API_KEY" --data-binary "@contracts/sample_request.json"
```

Streamlit affiche la probabilité de churn, la classe, le niveau de risque et la version du modèle. Les graphiques SHAP globaux sont visibles s'ils sont disponibles. L'explication SHAP individuelle par l'API reste une évolution.

## 9. Déploiement Kubernetes

Les manifestes de `k8s/` définissent les services, déploiements, sondes, ressources, HPA, RBAC et NetworkPolicies. Kustomize sépare les configurations staging et production.

```powershell
kubectl apply --dry-run=client -k k8s/staging/
kubectl apply --dry-run=client -k k8s/production/
```

Le staging a été testé pendant le développement, notamment pour la recréation de pods et l'isolation réseau. Avant un déploiement effectif, configurer le cluster Minikube, les images, le manifeste et le Secret API hors Git, conformément à [docs/m3-infrastructure.md](docs/m3-infrastructure.md). L'overlay production a fait l'objet d'une validation en dry-run ; aucun déploiement de production n'est revendiqué.

## 10. Supervision et sécurité opérationnelle

La stack de monitoring dédiée peut fonctionner avec une API simulée afin de tester les alertes de manière contrôlée, puis être complétée par les sondes et les métriques de l'API réelle. Éviter de lancer simultanément des configurations Compose exposant les mêmes ports.

```powershell
if (-not $env:CHURN_API_KEY) {
    $env:CHURN_API_KEY = [guid]::NewGuid().ToString("N")
}
docker compose -f docker-compose.monitoring.yml up -d --build
```

Pour l'extension API réelle, le service `api-real` utilise l'image locale `churn-api:integration` dans la configuration testée :

```powershell
docker build -t churn-api:integration -f Dockerfile .
docker compose -f docker-compose.monitoring.yml -f docker-compose.real-api.yml config --quiet
docker compose -f docker-compose.monitoring.yml -f docker-compose.real-api.yml up -d
docker compose -f docker-compose.monitoring.yml -f docker-compose.real-api.yml exec prometheus promtool check config /etc/prometheus/prometheus.yml
```

| Service | Adresse locale de la stack dédiée |
| --- | --- |
| Grafana | http://127.0.0.1:3001 |
| Prometheus | http://127.0.0.1:9090 |
| Alertmanager | http://127.0.0.1:9093 |
| API réelle supervisée | http://127.0.0.1:8002 |
| API simulée | http://127.0.0.1:8001 |

Cinq tableaux de bord Grafana sont fournis : API simulée, API réelle, Data Drift, sécurité du modèle et Continuous Training. La configuration Prometheus de l'API réelle contient 15 règles d'alerte.

Les contrôles couvrent la disponibilité HTTP, la latence P95, les erreurs, les requêtes, la distribution des prédictions, la dérive, l'intégrité du modèle et la fraîcheur des contrôles CT.

### Détection de dérive

Evidently compare les distributions du jeu d'entraînement et de nouvelles données de la réserve CT. Le seuil global est de 30 % de variables en dérive.

| Scénario documenté | Variables en dérive | Résultat |
| --- | ---: | --- |
| Normal | 0/19 | Pas de dérive |
| Simulé | 16/19 (84,21 %) | Dérive détectée |

La simulation ne représente pas un flux réel de clients. Le périmètre des variables surveillées n'est pas nécessairement identique aux 18 features du classifieur.

### Intégrité du modèle

L'API et l'exporteur de sécurité vérifient le modèle contre le manifeste SHA-256. Une incohérence a été détectée pendant l'intégration initiale : l'API a retourné HTTP 503 et Alertmanager a reçu une alerte critique. Le retour à HTTP 200 a été observé après récupération de l'artefact conforme, sans contournement du contrôle.

## 11. Continuous Training et contrôle de promotion

Le scheduler effectue un contrôle périodique (300 secondes). En mode automatique, un entraînement ne peut être envisagé qu'en présence de dérive et après validation de l'intégrité et de la fraîcheur des rapports. Le challenger est comparé à une référence sur une validation CT commune, distincte du test final.

Pour l'expérience documentée, 590 observations supplémentaires sont utilisées pour l'entraînement et 254 pour la validation CT.

| Métrique | Référence locale | Challenger |
| --- | ---: | ---: |
| F1-score | 59,30 % | 58,76 % |
| Recall | 76,12 % | 77,61 % |
| Précision | 48,57 % | 47,27 % |
| ROC-AUC | 82,26 % | 82,33 % |

Le Quality Gate a rejeté les deux candidats testés ; aucune promotion automatique n'a eu lieu. La référence de comparaison était un modèle réentraîné localement, pas un champion officiel.

Le suivi MLflow CT dispose d'une configuration dédiée :

```powershell
docker compose -f docker-compose.ct-mlflow.yml up -d
```

Ne pas démarrer un deuxième serveur sur le port 5000 si un serveur MLflow est déjà actif. Après installation des dépendances CT et disponibilité des rapports et des données :

```powershell
python -m continuous_training.ct_pipeline --mode auto
python -m continuous_training.ct_scheduler --once
```

Le module `continuous_training/promotion_guard.py` vérifie les conditions préalables à une promotion et prépare une planification de rollback ; il ne réalise pas de déploiement ou de rollback automatique en production.

## 12. Tests et état de validation

```powershell
python -m pytest -q
python -m unittest security.test_verify_model continuous_training.test_promotion_guard -v
```

Bilan documenté pendant l'intégration finale :

| Contrôle | Résultat |
| --- | --- |
| Pytest local | 62 tests réussis, 1 ignoré |
| Suite dédiée sécurité et promotion | 20 tests réussis |
| SHA-256 du modèle officiel local | Correspondance confirmée |
| GitHub Actions, PR d'intégration | Contrôles réussis après résolution des dépendances CI |
| Image FastAPI après fusion des fichiers | Construction réussie |
| Image Streamlit après fusion des fichiers | Confirmation à refaire suite à l'arrêt du moteur Docker |
| Kubernetes | Staging testé pendant le développement ; production validée en dry-run |

Les suites Pytest et unittest se recouvrent : leurs nombres ne doivent pas être additionnés. Les résultats sont ceux des validations communiquées ; ils ne constituent pas une certification de sécurité ou de disponibilité en production.

## 13. Organisation Git et précautions

Les contributions ont été intégrées dans `develop` via des Pull Requests et des commits de fusion. `main` est destinée aux versions validées. Les tags de release identifient les versions publiées.

- Ne pas versionner les secrets, les identifiants de stockage, les fichiers `.env` réels, les modèles et données suivis par DVC ni les rapports locaux générés.
- Utiliser des identifiants de confiance et des droits limités ; garder les configurations locales hors Git.
- Les empreintes SHA-256 attestent la correspondance à une référence de confiance, pas l'innocuité intrinsèque d'un pickle ni l'absence d'empoisonnement sémantique.
- Ne pas modifier les empreintes pour neutraliser une erreur d'intégrité.

## 14. Limites et perspectives

- Automatiser le build, le scan Trivy et la publication à partir d'artefacts accessibles à la CI.
- Confirmer la construction et l'intégration Streamlit sur la révision finale.
- Optimiser le seuil de classification selon les coûts métier.
- Renforcer la sécurité des artefacts par l'analyse ModelScan, la signature Cosign et une politique de confiance.
- Valider le rollback et la robustesse adversariale dans un environnement maîtrisé.
- Préparer une infrastructure de stockage et de suivi authentifiée et adaptée à un déploiement réel.
- Vérifier les conditions de licence du dataset et du projet d'origine avant toute redistribution.

## Crédits

Projet réalisé dans le cadre du module SecMLOps à l'ENSA El Jadida. Jeu de données IBM Telco Customer Churn et projet initial [ML-Churn-Predictor](https://github.com/ashbix23/ML-Churn-Predictor). Les contributions de l'équipe portent sur l'industrialisation, la sécurisation et la supervision du cycle de vie du modèle.
