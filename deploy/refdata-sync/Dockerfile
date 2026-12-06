FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SYNC_MODE=seed-minimal \
    REFDATA_DIR=/data/refdata

RUN pip install --no-cache-dir pyarrow httpx

COPY sync.py /app/sync.py
COPY README.md /app/README.md

CMD ["sh", "-c", "python /app/sync.py --mode ${SYNC_MODE:-seed-minimal} --target ${REFDATA_DIR:-/data/refdata}"]
