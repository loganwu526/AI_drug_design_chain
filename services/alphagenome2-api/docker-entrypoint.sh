#!/bin/sh
set -eu

PORT="${PORT:-8000}"

if [ "$(id -u)" = "0" ]; then
  mkdir -p /app/backend/data
  chown -R appuser:appuser /app/backend/data
  exec setpriv --reuid=appuser --regid=appuser --clear-groups -- \
    uvicorn backend.app.main:app --host 0.0.0.0 --port "$PORT" --proxy-headers --forwarded-allow-ips='*'
fi

exec uvicorn backend.app.main:app --host 0.0.0.0 --port "$PORT" --proxy-headers --forwarded-allow-ips='*'
