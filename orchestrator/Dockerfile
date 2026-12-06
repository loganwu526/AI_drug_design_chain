FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8010 \
    PIPELINE_ROOT=/data/pipeline \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PIP_NO_INDEX=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir \
    fastapi>=0.115.0 \
    uvicorn>=0.30.0 \
    pydantic>=2.9.0 \
    httpx>=0.27.0 \
    pyarrow>=15.0.0 \
    duckdb>=1.0.0 \
    networkx>=3.3 \
    pydantic-settings>=2.5.0

COPY orchestrator /app/orchestrator
COPY libs /app/libs
COPY services/ddi-graphrag /app/services/ddi-graphrag

RUN mkdir -p /data/pipeline

EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8010\")}/api/chain/health', timeout=3)"

CMD ["sh", "-c", "uvicorn orchestrator.api.main:app --host 0.0.0.0 --port ${PORT:-8010}"]
