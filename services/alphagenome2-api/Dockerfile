# syntax=docker/dockerfile:1

# Stage 1: Build Vite + React + TypeScript frontend bundle
FROM node:20-slim AS frontend-builder
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Production Python FastAPI + AlphaGenome 2 runtime
FROM python:3.12-slim AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    PIP_NO_INDEX=1 \
    INTERNAL_WORKER_ALLOWLIST="ag2-client,cellgemma-vllm,orchestrator-api,docking-studio,ddi-graphrag"

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt && \
    pip install --no-cache-dir --prefer-binary alphagenome && \
    addgroup --system appuser && \
    adduser --system --ingroup appuser --home /home/appuser appuser && \
    mkdir -p /app/backend/data

COPY backend/ ./backend/
COPY --from=frontend-builder /frontend/dist/ ./frontend/dist/
COPY docker-entrypoint.sh /app/docker-entrypoint.sh

RUN sed -i 's/\r$//' /app/docker-entrypoint.sh && \
    chmod +x /app/docker-entrypoint.sh && \
    chown -R appuser:appuser /app/backend/data

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/api/v1/health', timeout=3)"

ENTRYPOINT ["/app/docker-entrypoint.sh"]
