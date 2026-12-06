FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir fastapi uvicorn[standard] pydantic httpx

COPY auth_middleware.py /app/auth_middleware.py

EXPOSE 8070

CMD ["uvicorn", "auth_middleware:app", "--host", "0.0.0.0", "--port", "8070"]
