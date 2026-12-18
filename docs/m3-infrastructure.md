# M3 — Serving & Infrastructure (FastAPI, Streamlit, Docker, Kubernetes)

## 1. Périmètre et architecture

Le rôle **Membre 3** assure l'exposition sécurisée, la conteneurisation et l'orchestration du service de prédiction du churn :

- **API FastAPI (`api/`)** : endpoints `GET /health`, `GET /ready`, `GET /version`, `GET /metrics`, `POST /predict` (protégé par `X-API-Key` comparé en temps constant via `hmac.compare_digest` et validation Pydantic stricte alignée sur `contracts/schema.json`).
- **Vérification d'intégrité au démarrage (`api/inference.py`)** : le pipeline `models/model.joblib` est chargé une seule fois au démarrage uniquement si son empreinte SHA-256 correspond à `contracts/model_manifest.json` ; sinon `/ready` et `/predict` retournent `503 Service Unavailable`.
- **Interface Streamlit (`app.py`)** : découplée du modèle ML, elle interroge l'API FastAPI via HTTP (`CHURN_API_URL`, `CHURN_API_KEY` côté serveur).
- **Docker & Docker Compose** : images `python:3.13-slim` non-root (`UID 10001`), `.dockerignore` minimal, profils `serving`, `tracking`, `monitoring`.
- **Kubernetes (`k8s/`)** : manifestes Kustomize (`base/`, `staging/`, `production/`), probes (`startup`, `readiness`, `liveness`), HPA CPU, RBAC minimal, `NetworkPolicy` appliquée par **Calico**, conteneurs durcis (`readOnlyRootFilesystem`, `drop ALL`), et labs pédagogiques (`k8s/labs/`).

---

## 2. Démarrage rapide — API & Tests locaux

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-api.txt pytest
pytest tests -v
```

Lancement local de l'API et de Streamlit :

```powershell
$env:CHURN_API_KEY = "ma-cle-locale-dev"
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Dans un second terminal :
$env:CHURN_API_KEY = "ma-cle-locale-dev"
streamlit run app.py
```

---

## 3. Docker, Scan Trivy et Docker Compose

```powershell
docker build -t churn-api:dev .
docker build -f Dockerfile.streamlit -t churn-streamlit:dev .

# Vérification non-root (uid=10001)
docker run --rm churn-api:dev id

# Scan de sécurité des vulnérabilités corrigeables
trivy image --severity HIGH,CRITICAL --ignore-unfixed churn-api:dev

# Lancement avec Docker Compose (profil serving)
Copy-Item .env.example .env
docker compose --profile serving up -d --build
docker compose ps
docker compose --profile serving down
```

> **Note Trivy :** le paquet `setuptools` dans `site-packages` a été mis à niveau (`>=78.1.1`) pour corriger `CVE-2025-47273`. Un éventuel résidu signalé par Trivy correspond au wheel interne `ensurepip/_bundled` de l'image officielle Python, non utilisé à l'exécution. Les CVE Debian sans correctif amont sont documentées et filtrées par `--ignore-unfixed`.

---

## 4. Kubernetes (Minikube + Calico + Kustomize)

```powershell
minikube start -p mlops-churn --cpus=4 --memory=3794 --cni=calico
minikube -p mlops-churn addons enable metrics-server

minikube -p mlops-churn image load churn-api:dev
minikube -p mlops-churn image load churn-streamlit:dev

kubectl create namespace staging
kubectl -n staging create secret generic churn-api-secret --from-literal=CHURN_API_KEY=ma-cle-locale-dev
kubectl apply -k k8s/staging/
```

Vérifications et accès local :

```powershell
kubectl -n staging get pods,svc,deploy,hpa,networkpolicy
kubectl top pods -n staging
kubectl -n staging port-forward svc/churn-api 8000:8000
kubectl -n staging port-forward svc/churn-streamlit 8501:8501
```

---

## 5. Sécurité infrastructure et Labs (`k8s/labs/`)

- **Moindre privilège :** `ServiceAccount` dédiés (`automountServiceAccountToken: false`), `Role`/`RoleBinding` limités à la lecture de `churn-config`.
- **Durcissement Pod/Conteneur :** `runAsNonRoot: true` (`10001`), `allowPrivilegeEscalation: false`, `readOnlyRootFilesystem: true`, `capabilities.drop: ["ALL"]`, `seccompProfile: RuntimeDefault`.
- **Isolation réseau (Calico) :** `churn-api-netpol` n'autorise le trafic entrant sur `:8000` qu'à partir des Pods `app: churn-streamlit` et `app: prometheus`.
- **Labs pédagogiques (`k8s/labs/`) :** `ResourceQuota`, `LimitRange`, `StatefulSet` avec `volumeClaimTemplates`, `DaemonSet`, `Job`, `CronJob`, `NodePort`, `LoadBalancer`, `ExternalName`, `podAntiAffinity` (à tester ponctuellement dans le namespace `labs` avec `kubectl apply -f k8s/labs/`).

---

## 6. Dépannage connu

- **Désalignement SHA-256 `model.joblib` vs `contracts/model_manifest.json` :** si `dvc repro` a régénéré `models/model.joblib` sans relancer `scripts/ml/log_mlflow.py`, `/ready` retourne `503`. Régénérer le manifeste côté M1/M4, ou monter temporairement un manifeste local en test (`CHURN_MANIFEST_PATH` / ConfigMap `churn-local-manifest`).
- **HPA `<unknown>` ou `Metrics API not available` :** vérifier que `metrics-server` est activé et prêt (`kubectl -n kube-system get pods`).
