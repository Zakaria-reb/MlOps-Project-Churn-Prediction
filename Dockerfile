FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app.py .
COPY src/ ./src/
COPY data/WA_Fn-UseC_-Telco-Customer-Churn.csv ./data/WA_Fn-UseC_-Telco-Customer-Churn.csv
COPY models/xgboost.pkl ./models/xgboost.pkl

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]