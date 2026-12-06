FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8088 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PIP_NO_INDEX=1 \
    INTERNAL_WORKER_ALLOWLIST="unidock-worker,boltz2-worker,admet-txgemma-worker,aizynth-worker,orchestrator-api"

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    libxrender1 \
    libxext6 \
    libexpat1 \
    && curl -fsSL https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_linux_x86_64 -o /usr/local/bin/vina \
    && chmod +x /usr/local/bin/vina \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt rdkit

COPY . /app

RUN mkdir -p /app/data/work /app/data/runs

EXPOSE 8088

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8088}"]
