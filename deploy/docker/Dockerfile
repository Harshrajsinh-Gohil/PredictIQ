# PredictIQ single-container image: FastAPI serves the API and the built React app.
# Build from the repository root:
#   docker build -f deploy/docker/Dockerfile -t predictiq:1.0.0 .

# --- Stage 1: build the frontend ---
FROM oven/bun:1 AS frontend
WORKDIR /src/frontend
COPY frontend/package.json frontend/bun.lock ./
RUN bun install --frozen-lockfile
COPY frontend/ ./
RUN bun run build

# --- Stage 2: Python runtime ---
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PREDICTIQ_ENV=production \
    PREDICTIQ_STORAGE_DIR=/data/storage \
    PREDICTIQ_DATABASE_URL=sqlite:////data/predictiq.db

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin predictiq

WORKDIR /app

# Install Python dependencies first so this layer is cached between code changes.
COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend/ backend/
COPY --from=frontend /src/frontend/dist frontend/dist

RUN mkdir -p /data/storage && chown -R predictiq:predictiq /data /app

USER predictiq
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/health/ready || exit 1

# One worker only: background jobs and rate limits live in process memory.
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
