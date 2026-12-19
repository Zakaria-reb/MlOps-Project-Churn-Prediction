FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/appuser

WORKDIR /app

# Mise à jour système et création d'un utilisateur non-root
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 appgroup \
    && useradd --create-home --uid 10001 --gid 10001 --shell /usr/sbin/nologin appuser

# Installation des dépendances de l'API
COPY requirements-api.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt \
    && pip install --no-cache-dir --upgrade "setuptools>=78.1.1"

# Copie du code source
COPY --chown=10001:10001 api/ ./api/
COPY --chown=10001:10001 src/ ./src/

# Copie du modèle et de son manifeste
COPY --chown=10001:10001 models/model.joblib ./models/model.joblib
COPY --chown=10001:10001 contracts/model_manifest.json ./contracts/model_manifest.json

# Exécution avec un utilisateur non-root
USER 10001:10001

EXPOSE 8000

# Vérification de disponibilité de l'API
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Démarrage de FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]