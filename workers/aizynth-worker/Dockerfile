# Pure CPU Retrosynthesis & Synthetic Accessibility Worker
FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MAX_TRANSFORMS="5" \
    TIME_LIMIT_SEC="60" \
    AIZYNTH_CONFIG_PATH="/data/refdata/aizynth/config.yml" \
    HF_HUB_OFFLINE="1" \
    TRANSFORMERS_OFFLINE="1" \
    HF_DATASETS_OFFLINE="1" \
    PIP_NO_INDEX="1"

RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    pydantic \
    rdkit \
    onnxruntime \
    aizynthfinder

COPY mock_server.py /app/mock_server.py
COPY server.py /app/server.py

EXPOSE 8004
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8004"]
