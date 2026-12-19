ARG PYTHON_VERSION=3.15.2

FROM python:${PYTHON_VERSION}-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt .

RUN python -m pip install \
    --no-cache-dir \
    -r requirements-runtime.txt

COPY src/ ./src/
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY artifacts/ ./artifacts/
COPY reports/ ./reports/
COPY streamlit/ ./.streamlit/
COPY datasets/processed/serving_customers.csv ./datasets/processed/
COPY datasets/processed/customer_segments.csv ./datasets/processed/

RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", "--port", "8000"]