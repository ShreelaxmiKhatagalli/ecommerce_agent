# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install deps first for layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy source
COPY app ./app
COPY config.yaml ./config.yaml
COPY docs ./docs
COPY README.md Makefile ./

# Non-root user
RUN useradd -m appuser
USER appuser

EXPOSE 8000

# If your FastAPI app is in app/api/http_server.py use this:
# CMD ["python", "-m", "uvicorn", "app.api.http_server:app", "--host", "0.0.0.0", "--port", "8000"]

# If your FastAPI app is in app/main.py, use this instead:
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
