
FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app.py .
COPY src/ ./src/
COPY data/WA_Fn-UseC_-Telco-Customer-Churn.csv ./data/WA_Fn-UseC_-Telco-Customer-Churn.csv
COPY models/model.joblib ./models/model.joblib
COPY contracts/model_manifest.json ./contracts/model_manifest.json

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
